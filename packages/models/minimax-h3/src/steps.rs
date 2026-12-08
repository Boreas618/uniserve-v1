//! Per-function step execution for [`MinimaxH3`]: prompt encoding, noise initialization,
//! condition projection, denoising, video/audio decoding, and timeline splicing.

use layers::ops::{
    AddNoise, AddNoiseArgs, EulerStep, EulerStepArgs, ScaleNoise, ScaleNoiseArgs, made,
};
use layers::prelude::*;

use crate::audio::AudioDecoder;
use crate::network::{self, Transformer};
use crate::packing::{self, Layout, VideoRequest};
use crate::plan::{Call, DRAW, PIXELS, SAMPLES, buffer, layout_rows, video_request};
use crate::request::FRAMES;
use crate::{H3State, MinimaxH3, part, splice, vae};

/// Device index and coordinate tables uploaded once per denoising call for this rank's row slice.
struct DenoiseTables {
    positions: Tensor,
    groups: Tensor,
    modulation_rows: Tensor,
    embedded: Tensor,
    tables: Vec<Tensor>,
    audio_places: Tensor,
    video_places: Tensor,
}

impl MinimaxH3 {
    /// Encodes the prompt tokens and any presented condition frames into the `text` context.
    pub(crate) fn encode(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        // The prompt's ids on the host, and the patch grid and patch rows of each condition it
        // presents, in condition order, from the frames the base decoded of it: an image's one
        // frame, or a video's sampled frames.
        let (media, _) = self.call(batch)?;
        let encoder = part(&self.text_encoder, "text encoder")?;
        let prompt = media.prompt.clone();
        let mut grids: Vec<[usize; 3]> = Vec::new();
        let mut patches = Vec::new();

        for (index, condition) in media.conditions.iter().enumerate() {
            let Some(vision) = &condition.vision else {
                continue;
            };
            let grid = vision.grid.map(|extent| extent as usize);
            let decoded = batch.workspace(&buffer(PIXELS, index))?;
            let &[_, height, width, channels] = decoded.shape().as_slice() else {
                return Err(Error::new(format!(
                    "a condition's frames are [frames, height, width, 3], not {:?}",
                    decoded.shape()
                )));
            };
            let frame = |at: usize| {
                decoded
                    .narrow(0, at, 1)?
                    .reshape(&[height, width, channels])
            };
            let frames = match vision.frames.as_slice() {
                [] => vec![frame(0)?],
                sampled => sampled
                    .iter()
                    .map(|&at| frame(at as usize))
                    .collect::<Result<Vec<_>>>()?,
            };
            patches.push(encoder.vision_patches(&frames, grid)?);
            grids.push(grid);
        }
        // A prompt that presents no condition reads no pixels.
        let images = match patches.as_slice() {
            [] => Tensor::unbound(),
            patches => concat(&patches.iter().collect::<Vec<_>>(), 0)?,
        };
        drop(patches);

        let ids = batch.ids;
        let (_, features) = batch.contexts.text.split();
        encoder.encode((&prompt, ids), (&grids, &images), features)?;
        Ok(Outputs::default())
    }

    /// Draws every normal value of the request from its seed as the reference serving path does
    /// (hao-ai-lab UniServe's `MediaBuilder.stage_request`): one CPU generator seeded with the
    /// request's seed (`torch.Generator().manual_seed(seed)`, FP32) draws, in turn and each
    /// continuing the stream the previous left, each visual condition's anchoring draw in packed
    /// order over its latent `[channels, frames, height, width]` (`condition_noise_shapes`), the
    /// video's initial latent over `[channels, frames, height, width]`, and the audio's over its
    /// rows. Audio references draw nothing: they are conditioned at their posterior's mean.
    pub(crate) fn noise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, _) = self.call(batch)?;
        let seed = media.seed;
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);

        // The draws' destinations in stream order: the conditions' draw buffers, then the
        // latents' pages viewed at the request's extents.
        let mut targets = Vec::new();
        for index in packing::condition_order(&request) {
            if packing::condition_rows(&request.conditions[index]).1 > 0 {
                let lent = batch.workspace(&buffer(DRAW, index))?;
                targets.push(lent.reshape(&lent.shape())?);
            }
        }
        for (context, extents) in [
            (&mut batch.contexts.video, layout.video),
            (&mut batch.contexts.audio, layout.audio),
        ] {
            let (_, lent) = context.split();
            targets.push(latent_view(lent, extents)?);
        }

        // The base draws the normals natively: millions of draws a clip.
        let shapes: Vec<Vec<usize>> = targets.iter().map(Tensor::shape).collect();
        let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        let drawn = Tensor::normals(&shapes, seed)?;
        for (target, values) in targets.iter_mut().zip(drawn) {
            target.slice_set(&values.to_device(target)?, 0, 0)?;
        }
        Ok(Outputs::default())
    }

    /// The schedule's start: unit noise for the released grid and the DMD ladders, the draw
    /// scaled to the first node's level for a parallel-decoding student
    /// (`vllm-omni:models/minimax_h3/pipeline_minimax_h3.py:2269-2270`).
    pub(crate) fn start(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let Some((video_sigma, audio_sigma)) = self.config.schedule.start_sigmas() else {
            return Ok(Outputs::default());
        };
        let (media, _) = self.call(batch)?;
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);

        for (context, extents, sigma) in [
            (&mut batch.contexts.video, layout.video, video_sigma),
            (&mut batch.contexts.audio, layout.audio, audio_sigma),
        ] {
            let (_, lent) = context.split();
            if sigma == 1.0 || lent.handle() == 0 {
                continue;
            }
            let mut latent = latent_view(lent, extents)?;
            let scaled = made(|out| {
                call::<ScaleNoise>(ScaleNoiseArgs {
                    sample: &latent,
                    sigma,
                    out,
                })
            })?;
            latent.slice_set(&scaled, 0, 0)?;
        }
        Ok(Outputs::default())
    }

    /// Refines the prompt's features into the conditioning's prompt rows.
    pub(crate) fn condition(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, _) = self.call(batch)?;
        let (request, capacity) = video_request(media);

        let (source, _) = batch.contexts.text.split();
        let features = source
            .narrow(0, 0, capacity.text_rows as usize)?
            .to_dtype(self.network()?.refiner.dtype())?;
        let refined = self
            .network()?
            .refiner
            .forward(&features, request.text_tokens)?;
        drop(features);

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&refined.to_dtype(dtype)?, 0, 0)?;
        Ok(Outputs::default())
    }

    /// Writes a visual condition's rows into the conditioning from row `start`: its pixels
    /// encoded to its latent, anchored at its draw (`t · clean + (1 − t) · draw` at the visual
    /// condition's time), as patch rows projected by the network's input projection.
    ///
    /// The pixels are the condition's frames the base decoded (`[frames, height, width, 3]`
    /// U8): its leading frames the VAE encodes, normalized by the VAE's statistics.
    pub(crate) fn condition_media(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, planned) = self.call(batch)?;
        let Call::ConditionMedia { condition, start } = planned else {
            return Err(Error::new("a visual condition's call states its rows"));
        };
        let frames = media.conditions[condition].frames as usize;

        let decoded = batch.workspace(&buffer(PIXELS, condition))?;
        let pixels = vae::normalized(&decoded.narrow(0, 0, frames)?)?;
        let draw = batch.workspace(&buffer(DRAW, condition))?;
        let latent = part(&self.video_encoder, "video encoder")?.encode(&pixels)?;
        drop(pixels);
        let clean = Transformer::patchify(&latent)?;
        let anchor = Transformer::patchify(draw)?;
        drop(latent);
        let mut anchored = Tensor::unbound();
        call::<AddNoise>(AddNoiseArgs {
            sample: &clean,
            noise: &anchor,
            t: network::VISUAL_CONDITION_TIME,
            out: &mut anchored,
        })?;
        let rows = self.network()?.transformer.project_video(&anchored)?;

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&rows.to_dtype(dtype)?, 0, start)?;
        Ok(Outputs::default())
    }

    /// Writes a condition's soundtrack rows into the conditioning from row `start`: the samples
    /// the base decoded (`[2, samples]` FP32), each channel padded with zeros to whole hops,
    /// encoded to the latent rows of its posterior's mean and projected by the network's audio
    /// input projection. An audio condition is anchored at its clean
    /// latent: the reference's audio condition time is one, at which the anchor draws nothing.
    pub(crate) fn condition_audio(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let Call::ConditionAudio { condition, start } = self.call(batch)?.1 else {
            return Err(Error::new("a soundtrack condition's call states its rows"));
        };

        // The decoded `[2, samples]` track, each channel right-padded with zeros to whole hops.
        let encoder = part(&self.audio_encoder, "audio encoder")?;
        let decoded = batch.workspace(&buffer(SAMPLES, condition))?;
        let &[channels, samples] = decoded.shape().as_slice() else {
            return Err(Error::new(format!(
                "a condition's soundtrack is [channels, samples], not {:?}",
                decoded.shape()
            )));
        };
        let padded = samples.next_multiple_of(encoder.hop());
        let mut track = decoded.zeros_on(&[channels, padded], decoded.dtype())?;
        track.slice_set(decoded, 1, 0)?;
        let rows = encoder.encode(&track.reshape(&[channels, 1, padded])?)?;
        drop(track);
        let projected = self.network()?.transformer.project_audio(&rows)?;
        drop(rows);

        let (_, conditioning) = batch.contexts.conditioning.split();
        let dtype = conditioning.dtype();
        conditioning.slice_set(&projected.to_dtype(dtype)?, 0, start)?;
        Ok(Outputs::default())
    }

    /// One evaluation of the network on the request's latents, and the solver's step of each.
    pub(crate) fn denoise(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let network = self.network()?;
        let (media, call) = self.call(batch)?;
        let Call::Denoise { step } = call else {
            return Err(Error::new("a denoising call states its step"));
        };
        let (request, capacity) = video_request(media);
        let layout = self.layout(&request, &capacity);
        let max_rows = self.max_rows(&capacity)?;
        let transformer = &self.config.transformer;
        let schedule = &self.config.schedule;
        if step >= schedule.num_steps() {
            return Err(Error::new(format!(
                "step {step} of a schedule of {}",
                schedule.num_steps()
            )));
        }

        let rows = self.packed_rows(&request, &layout, max_rows)?;

        let (conditioning, _) = batch.contexts.conditioning.split();
        let (_, lent) = batch.contexts.video.split();
        let mut video = latent_view(lent, layout.video)?;
        let video_dims = video.shape();
        let video_rows = video_dims.iter().product::<usize>() / transformer.patch_width() as usize;
        let audio_rows = layout.audio.elements() / transformer.audio_channels as usize;

        let prepared =
            self.denoise_tables(&request, &layout, &rows, (video_rows, audio_rows), &video)?;

        // The packed rows: each modality's latent rows projected in FP32 and narrowed once into
        // the stack's type, after the conditioning's rows.
        let stack = conditioning.dtype();
        let video_hidden = network
            .transformer
            .project_video(&Transformer::patchify(&video)?)?
            .to_dtype(stack)?;
        let (_, lent) = batch.contexts.audio.split();
        let mut audio = latent_view(lent, layout.audio)?;
        let audio_shape = audio.shape();
        let audio_latent = audio.reshape(&[audio_rows, transformer.audio_channels as usize])?;
        let audio_hidden = network
            .transformer
            .project_audio(&audio_latent)?
            .to_dtype(stack)?;
        drop(audio_latent);
        let hidden = concat(&[conditioning, &audio_hidden, &video_hidden], 0)?
            .take(&prepared.embedded, 0)?;
        drop((audio_hidden, video_hidden));

        // The stack, modulated by the step's levels, over the sequence's rotary factors.
        let (cos, sin) = network.transformer.rotary_factors(&prepared.positions)?;
        let entries = network.modulation.entries(step, &video)?;
        let hidden = network.transformer.forward(
            &network.modulation,
            &entries,
            (hidden, &prepared.modulation_rows),
            (&cos, &sin),
            (&prepared.tables, max_rows),
        )?;
        let (video_velocity, audio_velocity) = network.transformer.velocities(
            &network.modulation,
            &entries,
            (&hidden, step),
            &prepared.groups,
        )?;
        drop(hidden);

        let (video_velocity, audio_velocity) =
            self.gather_velocities(video_velocity, audio_velocity)?;

        // Each modality's velocity rows in its own order, and the Euler step of its latents.
        let velocity = Transformer::unpatchify(
            &video_velocity.take(&prepared.video_places, 0)?,
            &video_dims,
        )?;
        // The step's levels are device values, so the launches of a step follow from the
        // request's layout alone and one captured step serves every step of the schedule.
        let levels = |(sigma, sigma_next): (f32, f32)| -> Result<Tensor> {
            Tensor::host(&[sigma, sigma_next], &[2])?.to_device(&prepared.video_places)
        };
        let advanced = euler_step(&video, &velocity, &levels(schedule.video_step(step))?)?;
        video.slice_set(&advanced, 0, 0)?;

        let velocity = audio_velocity
            .take(&prepared.audio_places, 0)?
            .reshape(&audio_shape)?;
        let advanced = euler_step(&audio, &velocity, &levels(schedule.audio_step(step))?)?;
        audio.slice_set(&advanced, 0, 0)?;

        Ok(Outputs::default())
    }

    /// Resolves the document row held at each packed sequence slot and checks it fits `max_rows`.
    fn packed_rows(
        &self,
        request: &VideoRequest,
        layout: &Layout,
        max_rows: usize,
    ) -> Result<Vec<u32>> {
        let parts = self.mesh.rows().parts as usize;
        let rows = match &self.config.vsa {
            Some(vsa) => {
                let mut tiled = packing::tiled_rows(request, layout, vsa);
                let padded = layout_rows(layout, Some(vsa), &self.mesh);
                let document = packing::document_rows(request, layout) as u32;
                tiled.resize(padded.max(tiled.len()), document);
                tiled
            }
            None => packing::dense_rows(request, layout, parts),
        };
        if rows.len() > max_rows {
            return Err(Error::new(format!(
                "a layout of {} packed rows on a deployment bounded at {max_rows}",
                rows.len()
            )));
        }
        Ok(rows)
    }

    /// Uploads the host layout tables for this rank's sequence interval to `device`.
    fn denoise_tables(
        &self,
        request: &VideoRequest,
        layout: &Layout,
        rows: &[u32],
        (video_rows, audio_rows): (usize, usize),
        device: &Tensor,
    ) -> Result<DenoiseTables> {
        let split = self.mesh.rows();
        let parts = split.parts as usize;
        let document = packing::document_rows(request, layout);
        let generated = video_rows + audio_rows;
        let zero_row = layout.zero_row();

        let upload = |values: &[u32]| -> Result<Tensor> {
            Tensor::host(values, &[values.len()])?.to_device(device)
        };
        let positions = packing::packed(&packing::positions(request, layout), rows, [0.0; 3]);
        let positions: Vec<f32> = (0..3)
            .flat_map(|axis| positions.iter().map(move |row| row[axis] as f32))
            .collect();
        let positions = Tensor::host(&positions, &[3, rows.len()])?.to_device(device)?;

        let tags = packing::tags(request, layout);
        let groups = packing::groups(request, layout);
        let modulation_rows: Vec<u32> = groups
            .iter()
            .zip(&tags)
            .map(|(group, tag)| group * 3 + tag)
            .collect();
        let mut embedded = packing::prefix_index(request, layout);
        embedded.truncate(document - generated);
        embedded.extend((zero_row + 1..zero_row + 1 + generated).map(|row| row as u32));

        // This rank's interval of the packed rows: the tables a row's own computation reads.
        let own = rows.len() / parts;
        let interval = |table: Vec<u32>| -> Result<Tensor> {
            let first = split.index as usize * own;
            upload(&table[first..first + own])
        };
        let groups = interval(packing::packed(&groups, rows, 0))?;
        let modulation_rows = interval(packing::packed(&modulation_rows, rows, 0))?;
        let embedded = interval(packing::packed(&embedded, rows, zero_row as u32))?;
        let tables = match &self.config.vsa {
            None => vec![
                upload(&[0, rows.len() as u32])?,
                upload(&[0, document as u32])?,
            ],
            Some(vsa) => {
                let (sizes, segments, keep) = packing::tile_table(rows, request, layout, vsa);
                vec![
                    upload(&sizes)?,
                    Tensor::host(&segments, &[segments.len()])?.to_device(device)?,
                    upload(&keep)?,
                ]
            }
        };

        // Where each modality's rows sit in the layout, in the modality's own order.
        let audio_places = upload(&packing::layout_rows_of(
            rows,
            document - generated,
            audio_rows,
        ))?;
        let video_places = upload(&packing::layout_rows_of(
            rows,
            document - video_rows,
            video_rows,
        ))?;

        Ok(DenoiseTables {
            positions,
            groups,
            modulation_rows,
            embedded,
            tables,
            audio_places,
            video_places,
        })
    }

    /// Gathers every rank's velocity rows in sequence order so every rank advances the same
    /// latents: Ulysses members' consecutive rows first, then the gather axis's intervals.
    fn gather_velocities(
        &self,
        video_velocity: Tensor,
        audio_velocity: Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let mut velocities = (video_velocity, audio_velocity);
        for (axis, split) in [
            (Axis::Sequence, self.mesh.sequence),
            (Axis::Gather, self.mesh.gather),
        ] {
            let ranks = split.parts as usize;
            if ranks > 1 {
                velocities = (
                    network::gathered(&velocities.0, axis, ranks)?,
                    network::gathered(&velocities.1, axis, ranks)?,
                );
            }
        }
        Ok(velocities)
    }

    /// Gathers one temporal unit's latent block from the denoised video trajectory.
    pub(crate) fn gather_video(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, call) = self.call(batch)?;
        let Call::GatherVideo { first, .. } = call else {
            return Err(Error::new("a clip's gather states its first latent frame"));
        };
        let clip = self.latent_clip(media);
        let (request, capacity) = video_request(media);
        let extents = self.layout(&request, &capacity).video;
        let (_, lent) = batch.contexts.video.split();
        let trajectory = latent_view(lent, extents)?.reshape(&[
            extents.channels as usize,
            (extents.frames * extents.height * extents.width) as usize,
        ])?;
        let lent = batch.workspace("block")?;
        let mut block = lent.reshape(&lent.shape())?;
        part(&self.video_decoder, "video decoder")?.gather(clip, &trajectory, first, &mut block)?;
        Ok(Outputs::default())
    }

    /// Decodes one temporal unit's gathered latent block into its frame raster.
    pub(crate) fn decode_video(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, call) = self.call(batch)?;
        let Call::DecodeVideo { .. } = call else {
            return Err(Error::new("a clip's decode states its clip"));
        };
        let clip = self.latent_clip(media);
        let decoder = part(&self.video_decoder, "video decoder")?;
        let lent = batch.workspace("raster")?;
        let mut raster = lent.reshape(&decoder.raster(clip))?;
        decoder.decode(clip, batch.workspace("block")?, &mut raster)?;
        Ok(Outputs::default())
    }

    /// Decodes the denoised audio latents into the float waveform and interleaved 16-bit PCM.
    pub(crate) fn decode_audio(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, _) = self.call(batch)?;
        let (request, capacity) = video_request(media);
        let extents = self.layout(&request, &capacity).audio;
        let (_, lent) = batch.contexts.audio.split();
        let latents = latent_view(lent, extents)?;
        let lent = batch.workspace("waveform")?;
        let mut waveform = lent.reshape(&lent.shape())?;
        part(&self.audio_decoder, "audio decoder")?.decode(
            extents.frames as usize,
            &latents,
            &mut waveform,
        )?;

        // The soundtrack the base muxes: the waveform's interleaved 16-bit samples.
        let lent = batch.workspace("pcm")?;
        AudioDecoder::pcm(&waveform, &mut lent.reshape(&lent.shape())?)?;
        Ok(Outputs::default())
    }

    /// Cross-fades a decoded clip against its predecessor's overlap tail and writes its RGB runs
    /// onto the final timeline.
    pub(crate) fn splice(&self, batch: &mut Batch<'_, H3State>) -> Result<Outputs> {
        let (media, call) = self.call(batch)?;
        let Call::Splice { unit, keep } = call else {
            return Err(Error::new(
                "a splice states its clip and the frames it keeps",
            ));
        };
        let decoder = part(&self.video_decoder, "video decoder")?;
        let clip = batch.workspace("raster")?;
        let lent = batch.workspace("shared")?;
        let mut shared = lent.reshape(&lent.shape())?;
        // The predecessor's own decode of the frames the two clips share, which its splice kept.
        let previous = (unit > 0).then_some(&shared);
        let runs = splice::splice(previous, clip, keep)?;

        // Each run's frames packed into the video's bytes from its place on the timeline: the
        // clip's first frame is `unit` clips' bodies in.
        let timeline = batch.workspace("rgb")?;
        let first = unit * FRAMES.clip_frames as usize;
        let mut written = 0;
        for (run, place) in runs {
            let frames = run.shape()[1];
            let mut frames_out = timeline.narrow(0, first + place as usize, frames)?;
            decoder.rgb(&run, &mut frames_out)?;
            written = written.max(place as usize + frames);
        }

        // The frames this clip shares with its successor, kept for the successor's splice: the
        // stream ran this clip's fade, which read the predecessor's, before this copy overwrites
        // them. The last clip has no successor.
        if unit + 1 < media.units as usize {
            shared.slice_set(&splice::shared(clip)?.contiguous()?, 0, 0)?;
        }
        // The frames this clip placed are final: the next clip's splice starts after them (its
        // fade reads this clip's own decode, not the timeline).
        Ok(Outputs::default().finishing("rgb", first as u32, written as u32))
    }
}

/// `sample + velocity · (sigma − sigma_next)` in FP32, `sigmas` the `[2]` FP32 levels
/// `(sigma, sigma_next)` on the device.
fn euler_step(sample: &Tensor, velocity: &Tensor, sigmas: &Tensor) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    call::<EulerStep>(EulerStepArgs {
        sample,
        velocity,
        sigmas,
        out: &mut out,
    })?;
    Ok(out)
}

/// The request's latents of `extents` within `lent`, the page the base lent of an overwritten
/// context (`[channels, cells]` at the deployment's longest video): its first elements, viewed in
/// place as `[channels, frames, height, width]`.
///
/// # Errors
///
/// A page of fewer elements than the request's latents.
pub(crate) fn latent_view(lent: &Tensor, extents: packing::Latent) -> Result<Tensor> {
    let held: usize = lent.shape().iter().product();
    let elements = extents.elements();
    if elements > held {
        return Err(Error::new(format!(
            "latents of {elements} elements in a page of {held}"
        )));
    }
    let shape = [
        extents.channels,
        extents.frames,
        extents.height,
        extents.width,
    ]
    .map(|extent| extent as usize);

    lent.reshape(&[held])?
        .narrow(0, 0, elements)?
        .reshape(&shape)
}
