//! End-to-end subprocess integration tests for `uniserve-media` over `service::Connection`
//! (`socketpair` + MessagePack + `SCM_RIGHTS` sealed `memfd` + lifeline + `service::exit_reason`).

#![cfg(test)]

use std::os::fd::AsRawFd as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use media::read::{AudioTransform, ImageTransform, VideoClip};
use media::subprocess::{Client, SupervisedClient};
use media::{Error, Rgb24Frames, audio_samples};
use proto::media::ArtifactMedia as _;

const FRAME_RATE: u32 = 24;
const AUDIO_RATE: u32 = 32_000;

fn media_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_uniserve-media"))
}

fn solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::new();
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

#[test]
fn long_lived_subprocess_roundtrips_probe_encode_mux_and_decode_over_memfd() {
    let mut client = Client::spawn(media_bin()).expect("spawn uniserve-media");
    let pid = client.pid();
    assert!(client.is_alive());

    client.ping().expect("ping");
    client.require_codecs().expect("require_codecs");

    // 1. Image probe and resize/crop over SCM_RIGHTS memfd.
    let png = solid_png(4, 4, [24, 96, 180]);
    let facts = client.probe_image(&png).expect("probe_image");
    assert_eq!(facts.format, "Png");
    assert_eq!((facts.width, facts.height), (4, 4));

    let cropped = client
        .read_image(
            &png,
            ImageTransform {
                resized: (4, 4),
                window: (1, 1, 2, 2),
            },
        )
        .expect("read_image");
    assert_eq!(cropped.bytes().len(), 2 * 2 * 3);
    assert_eq!(&cropped.bytes()[..3], &[24, 96, 180]);

    // 2. Encode two video units and an audio track into sealed MappedMedia memfds, then mux them
    //    back through the same long-lived process with zero extra byte copies.
    let (width, height, unit_frames) = (64_u32, 48_u32, 5_usize);
    let shade_a = vec![50_u8; unit_frames * width as usize * height as usize * 3];
    let shade_b = vec![190_u8; unit_frames * width as usize * height as usize * 3];
    let unit_a = client
        .encode_video_unit(
            Rgb24Frames {
                pixels: &shade_a,
                height,
                width,
            },
            FRAME_RATE,
        )
        .expect("encode unit A");
    let unit_b = client
        .encode_video_unit(
            Rgb24Frames {
                pixels: &shade_b,
                height,
                width,
            },
            FRAME_RATE,
        )
        .expect("encode unit B");

    let total_frames = 2 * unit_frames;
    let samples = audio_samples(total_frames, FRAME_RATE, AUDIO_RATE);
    let silence = vec![0_i16; samples * 2];
    let audio = client
        .encode_audio_track(&silence, samples, AUDIO_RATE)
        .expect("encode audio");

    client
        .open_mux(
            42,
            width,
            height,
            FRAME_RATE,
            AUDIO_RATE,
            &[unit_frames as u32, unit_frames as u32],
        )
        .expect("open_mux");
    client
        .append_units(42, &[&unit_a, &unit_b])
        .expect("append_units");
    client.set_audio(42, &audio).expect("set_audio");
    let mp4 = client.finish_mux(42).expect("finish_mux");
    assert!(!mp4.bytes().is_empty());

    // 3. Probe and decode the finalized MappedMedia MP4 over SCM_RIGHTS without copying.
    let container = client
        .probe_container_media(&mp4, &["mov"], Duration::from_secs(10))
        .expect("probe_container_media");
    let video = container.video.expect("video stream");
    assert_eq!(video.codec, "h264");
    assert_eq!((video.width, video.height), (width, height));
    assert_eq!(video.frames, total_frames as u64);

    let audio_stream = container.audio.expect("audio stream");
    assert_eq!(audio_stream.codec, "aac");
    assert_eq!(audio_stream.rate, AUDIO_RATE);
    assert_eq!(audio_stream.channels, 2);

    let track = client
        .decoded_track_media(&mp4)
        .expect("decoded_track_media");
    assert_eq!(track.rate, AUDIO_RATE);
    assert_eq!(track.channels, 2);
    assert!(track.samples >= samples);

    let decoded = client
        .read_video(
            &mp4,
            VideoClip {
                frame_rate: FRAME_RATE,
                resolution: (width, height),
                frames: total_frames as u32,
                vae_frames: total_frames as u32,
                start_frame: 0,
            },
        )
        .expect("read_video");
    let frame_bytes = width as usize * height as usize * 3;
    assert_eq!(decoded.bytes().len(), total_frames * frame_bytes);
    let first_avg = decoded.bytes()[..frame_bytes]
        .iter()
        .map(|&b| u64::from(b))
        .sum::<u64>()
        / frame_bytes as u64;
    let last_avg = decoded.bytes()[(total_frames - 1) * frame_bytes..]
        .iter()
        .map(|&b| u64::from(b))
        .sum::<u64>()
        / frame_bytes as u64;
    assert!(first_avg.abs_diff(50) <= 4, "first frame avg {first_avg}");
    assert!(last_avg.abs_diff(190) <= 4, "last frame avg {last_avg}");

    // 3b. Read audio over SCM_RIGHTS memfd and exercise low-level Container RPCs.
    let audio_pcm = client
        .read_audio(
            mp4.bytes(),
            AudioTransform {
                native_rate: AUDIO_RATE,
                start: 0,
                source_samples: samples,
                samples,
                rate: AUDIO_RATE,
            },
        )
        .expect("read_audio");
    assert_eq!(audio_pcm.bytes().len(), samples * 2 * size_of::<f32>());

    client
        .open_container(77, unit_a.bytes(), FRAME_RATE, AUDIO_RATE)
        .expect("open_container");
    let next_offset = client
        .append_container(77, unit_a.bytes(), 0)
        .expect("append_container");
    assert!(next_offset > 0);
    let standalone_mp4 = client
        .finish_container(77, audio.bytes())
        .expect("finish_container");
    assert!(!standalone_mp4.bytes().is_empty());

    // 4. Error kinds survive the subprocess boundary without crashing the reusable child.
    assert!(matches!(client.finish_mux(999), Err(Error::Invalid(_))));
    assert!(matches!(client.probe_image(&[]), Err(Error::Codec(_))));

    // All calls were handled by the exact same process, which exits cleanly on close.
    assert_eq!(client.pid(), pid);
    let status = client.close().expect("graceful close");
    assert!(status.success(), "expected exit 0, got {status}");
}

#[test]
fn supervised_client_auto_restarts_after_unexpected_child_crash() {
    let client = SupervisedClient::with_executable(media_bin());
    assert!(client.pid().is_none(), "child spawns lazily on first call");

    client.ping().expect("initial ping");
    client.require_codecs().expect("initial require_codecs");
    let first_pid = client.pid().expect("child is live");

    // Simulate a sudden crash (e.g. SIGKILL / OOM / FFmpeg fault) of `uniserve-media`.
    // SAFETY: signals this test's own child process.
    let rc = unsafe { libc::kill(first_pid as libc::pid_t, libc::SIGKILL) };
    assert_eq!(rc, 0);

    // Wait briefly for the kernel to mark the process terminated so the kill takes effect.
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.pid() == Some(first_pid) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }

    // The next stateless call transparently respawns a fresh `uniserve-media` child and succeeds.
    client.ping().expect("ping after crash recovery");
    client
        .require_codecs()
        .expect("require_codecs after crash recovery");
    let second_pid = client.pid().expect("respawned child is live");
    assert_ne!(
        first_pid, second_pid,
        "expected supervised client to respawn a new child PID"
    );
}

#[test]
fn subprocess_records_exit_reason_on_bad_channel_fd() {
    let reason = service::exit_reason::create().expect("exit reason memfd");
    let mut command = Command::new(media_bin());
    command
        .arg("--channel")
        .arg("999999")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    service::exit_reason::inherit(&mut command, &reason);

    let status = command.status().expect("run uniserve-media");
    assert!(!status.success());
    let recorded = service::exit_reason::read(&reason);
    assert!(
        recorded.contains("channel descriptor 999999"),
        "expected exit_reason to mention bad channel fd, got {recorded:?}"
    );
}

#[test]
fn subprocess_exits_when_lifeline_write_end_closes() {
    use std::os::fd::{FromRawFd as _, OwnedFd};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt as _;

    let (_ours, theirs) = UnixStream::pair().unwrap();
    let mut ends = [0; 2];
    // SAFETY: `pipe2` initializes both pipe descriptors.
    let rc = unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) };
    assert_eq!(rc, 0);
    // SAFETY: `pipe2` returned two newly owned descriptors.
    let (read_end, write_end) =
        unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };

    let channel_fd = theirs.as_raw_fd();
    let lifeline_fd = read_end.as_raw_fd();
    let mut command = Command::new(media_bin());
    command
        .arg("--channel")
        .arg(channel_fd.to_string())
        .arg(proto::LIFELINE_OPTION)
        .arg(lifeline_fd.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: only async-signal-safe `fcntl` runs in `pre_exec`.
    unsafe {
        command.pre_exec(move || {
            for fd in [channel_fd, lifeline_fd] {
                if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

    let mut child = command.spawn().expect("spawn uniserve-media");
    drop(theirs);
    drop(read_end);

    // Keep `_ours` open so only the lifeline EOF triggers exit.
    drop(write_end);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            assert!(!status.success(), "lifeline exit should return non-zero");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "uniserve-media did not exit after lifeline closed"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
