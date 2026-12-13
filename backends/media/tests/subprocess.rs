//! End-to-end subprocess integration tests for `hlse-media` over `service::Connection`
//! (`socketpair` + MessagePack + `SCM_RIGHTS` sealed `memfd` + lifeline + `service::exit_reason`).

#![cfg(test)]

use std::os::fd::AsRawFd as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use media::read::{AudioTransform, VideoClip};
use media::subprocess::{Client, SupervisedClient};
use media::{Error, Rgb24Frames};
use proto::media::ArtifactMedia as _;

const FRAME_RATE: u32 = 24;
const AUDIO_RATE: u32 = 32_000;

fn media_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_hlse-media"))
}

#[test]
fn long_lived_subprocess_roundtrips_probe_encode_mux_and_decode_over_memfd() {
    let mut client = Client::spawn(media_bin()).expect("spawn hlse-media");
    let pid = client.pid();
    assert!(client.is_alive());

    client.ping().expect("ping");
    client.require_codecs().expect("require_codecs");

    // 1. Encode two video units and an audio track into sealed MappedMedia memfds, then mux them
    //    back through the same long-lived process.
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
    let samples = (total_frames * AUDIO_RATE as usize) / FRAME_RATE as usize;
    let silence = vec![0_i16; samples * 2];
    let audio = client
        .encode_audio_track(&silence, samples, AUDIO_RATE)
        .expect("encode audio");

    client
        .open_container(unit_a.bytes(), FRAME_RATE, AUDIO_RATE)
        .expect("open_container");
    // Opening a second container while one is already open is refused before re-opening FFmpeg.
    assert!(matches!(
        client.open_container(unit_a.bytes(), FRAME_RATE, AUDIO_RATE),
        Err(Error::Invalid(_))
    ));
    let offset = client
        .append_container(unit_a.bytes(), 0)
        .expect("append unit A");
    assert!(offset > 0);
    let offset = client
        .append_container(unit_b.bytes(), offset)
        .expect("append unit B");
    assert!(offset > 0);
    let mp4 = client
        .finish_container(audio.bytes())
        .expect("finish_container");
    assert!(!mp4.bytes().is_empty());

    // 2. Probe and decode the finalized MappedMedia MP4 over SCM_RIGHTS.
    let container = client
        .probe_container(mp4.bytes(), &["mov"], Duration::from_secs(10))
        .expect("probe_container");
    let video = container.video.expect("video stream");
    assert_eq!(video.codec, "h264");
    assert_eq!((video.width, video.height), (width, height));
    assert_eq!(video.frames, total_frames as u64);

    let audio_stream = container.audio.expect("audio stream");
    assert_eq!(audio_stream.codec, "aac");
    assert_eq!(audio_stream.rate, AUDIO_RATE);
    assert_eq!(audio_stream.channels, 2);

    let track = client.decoded_track(mp4.bytes()).expect("decoded_track");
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

    // 3. Read audio over SCM_RIGHTS memfd.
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

    // 4. Error kinds survive the subprocess boundary without crashing the reusable child.
    assert!(matches!(
        client.finish_container(&[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        client.probe_container(&[], &["mov"], Duration::from_secs(1)),
        Err(Error::Codec(_) | Error::Invalid(_))
    ));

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

    // Simulate a sudden crash (e.g. SIGKILL / OOM / FFmpeg fault) of `hlse-media`.
    service::signal_process(first_pid, libc::SIGKILL).expect("kill media child");

    // Wait briefly for the kernel to mark the process terminated so the kill takes effect.
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.pid() == Some(first_pid) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }

    // The next call finds the child gone before it sends anything and spawns a fresh one.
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
        .arg(proto::LIFELINE_OPTION)
        .arg("999998")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    service::exit_reason::inherit(&mut command, &reason);

    let status = command.status().expect("run hlse-media");
    assert!(!status.success());
    let recorded = service::exit_reason::read(&reason);
    assert!(
        recorded.contains("channel descriptor 999999"),
        "expected exit_reason to mention bad channel fd, got {recorded:?}"
    );
}

#[test]
fn subprocess_exits_when_lifeline_write_end_closes() {
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt as _;

    let (_ours, theirs) = UnixStream::pair().unwrap();
    let (read_end, write_end) = service::pipe_cloexec().expect("lifeline pipe");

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

    let mut child = command.spawn().expect("spawn hlse-media");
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
            "hlse-media did not exit after lifeline closed"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

struct TempScript(std::path::PathBuf);

impl TempScript {
    fn new(name: &str, body: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "hlse-media-test-{name}-{}-{}.sh",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        // Materialize and chmod the script in a short-lived child so the multithreaded test
        // process never holds a writable fd to the executable inode across a sibling's fork(),
        // which would otherwise race with execve() and return ETXTBSY on Linux.
        let status = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                "printf '#!/bin/sh\\n%s\\n' \"$2\" > \"$1\" && chmod 755 \"$1\"",
                "mk-script",
            ])
            .arg(&path)
            .arg(body)
            .status()
            .expect("materialize helper script");
        assert!(status.success(), "helper script creation failed: {status}");
        Self(path)
    }
}

impl Drop for TempScript {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn transport_error_surfaces_stderr_when_child_exits_before_main_with_status_127() {
    let script = TempScript::new(
        "missing-so",
        "printf 'hlse-media: error while loading shared libraries: libavformat.so.62: cannot open shared object file: No such file or directory\\n' >&2\nexit 127",
    );

    let mut client = Client::spawn(&script.0).expect("spawn failing helper");
    let error = client
        .ping()
        .expect_err("ping must fail when child aborts before main");
    let message = error.to_string();
    assert!(
        matches!(error, Error::Codec(_)),
        "expected Error::Codec, got {error:?}"
    );
    assert!(
        message.contains("127"),
        "expected exit status 127 in error, got {message:?}"
    );
    assert!(
        message.contains("libavformat.so.62: cannot open shared object file"),
        "expected dynamic linker stderr in error, got {message:?}"
    );
}

#[test]
fn transport_error_waits_for_exiting_child_and_captures_stderr_on_eof() {
    let script = TempScript::new(
        "delayed-stderr",
        "printf 'fatal codec initialization error\\n' >&2\nexit 42",
    );

    let mut client = Client::spawn(&script.0).expect("spawn exiting helper");
    let error = client
        .ping()
        .expect_err("ping must fail when child exits on startup");
    let message = error.to_string();
    assert!(
        matches!(error, Error::Codec(_)),
        "expected Error::Codec, got {error:?}"
    );
    assert!(
        message.contains("42"),
        "expected exit status 42 in error, got {message:?}"
    );
    assert!(
        message.contains("fatal codec initialization error"),
        "expected child stderr in error, got {message:?}"
    );
}
