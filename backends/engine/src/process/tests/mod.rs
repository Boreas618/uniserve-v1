//! The control thread's handlers, endpoints and base objects, through the process's own types.

use proto::request::wire;

use super::ingress::{HandlerPool, PooledHandler, handlers, job_operation, job_outputs};

/// Every host's base objects, read through each host's object table.
mod objects;

/// The built-in video endpoints (`openai::Videos`) ask the daemon's job records for each
/// operation on a job, and respond to what the daemon read of them: a record as OpenAI's
/// video object, a listing of every record, a cancellation as a deletion, a download's head
/// for the bytes the daemon writes after it, and a refusal of the records with its status.
#[test]
fn the_video_endpoints_serve_the_job_records_the_daemon_reads() {
    use hlse::request::Action;
    use wire::job_request::Kind;

    let mut host = handlers::HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        handlers::HandlerContext::default(),
    )
    .expect("a handler host");
    let record = wire::JobRecord {
        id: "c0ffee".to_owned(),
        model: "FastH3".to_owned(),
        created_at: 100,
        completed_at: Some(160),
        expires_at: Some(3760),
        seconds: "5.167".to_owned(),
        num_frames: 124,
        fps: 24,
        size: "1344x768".to_owned(),
        status: wire::JobStatus::Completed as i32,
        completed_steps: 8,
        total_steps: 8,
        ..wire::JobRecord::default()
    };
    let mut respond = |head: &str, format: wire::FormatJob| -> (Kind, String) {
        let input = format!("{head} HTTP/1.1\r\nHost: local\r\n\r\n");
        let handlers::AcceptedFrame::Compute { key, request, .. } =
            host.accept(input.as_bytes()).expect("the request parses")
        else {
            panic!("{head} asks nothing of the base");
        };
        let asked = job_operation(&request).expect("an operation on the job records");
        let response = host
            .respond(&key, &request.accepted(), &job_outputs(format))
            .expect("the handler responds");
        assert!(response.finished);
        (asked, String::from_utf8(response.bytes).unwrap())
    };
    let read = |jobs: Vec<wire::JobRecord>| wire::FormatJob {
        jobs,
        ..wire::FormatJob::default()
    };
    let body = |response: &str| -> serde_json::Value {
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    let (asked, response) = respond("GET /v1/videos/c0ffee", read(vec![record.clone()]));
    assert_eq!(asked, Kind::Retrieve("c0ffee".to_owned()));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let video = body(&response);
    assert_eq!(
        (&video["id"], &video["object"], &video["status"]),
        (&"c0ffee".into(), &"video".into(), &"completed".into())
    );
    assert_eq!(
        (&video["expires_at"], &video["total_steps"]),
        (&3760.into(), &8.into())
    );

    let (asked, response) = respond("GET /v1/videos", read(vec![record.clone(); 2]));
    assert_eq!(asked, Kind::List(wire::JobList {}));
    assert_eq!(body(&response)["data"].as_array().unwrap().len(), 2);

    let (asked, response) = respond("DELETE /v1/videos/c0ffee", read(vec![record.clone()]));
    assert_eq!(asked, Kind::Cancel("c0ffee".to_owned()));
    assert_eq!(body(&response)["deleted"], true);

    let media = wire::FormatJob {
        jobs: vec![record],
        media: Some(wire::JobMedia {
            content_type: "video/mp4".to_owned(),
            length: 4096,
        }),
        ..wire::FormatJob::default()
    };
    let (asked, response) = respond("GET /v1/videos/c0ffee/content", media);
    assert_eq!(asked, Kind::Content("c0ffee".to_owned()));
    let lower = response.to_ascii_lowercase();
    assert!(lower.contains("content-type: video/mp4"), "{response}");
    assert!(lower.contains("content-length: 4096"), "{response}");
    assert!(response.ends_with("\r\n\r\n"), "the head alone: {response}");

    let refused = wire::FormatJob {
        failure: Some(wire::JobFailure {
            status: 404,
            code: "job_not_found".to_owned(),
            message: "no job `gone` is kept".to_owned(),
            param: None,
        }),
        ..wire::FormatJob::default()
    };
    let (_, response) = respond("GET /v1/videos/gone", refused);
    assert!(response.starts_with("HTTP/1.1 404"), "{response}");
    assert_eq!(body(&response)["error"]["code"], "job_not_found");

    // A video request computes: its lowering, not the records, creates its job.
    let handlers::AcceptedFrame::Compute { request, .. } = host
        .accept(b"POST /v1/videos HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
        .unwrap()
    else {
        panic!("a video request computes");
    };
    assert!(matches!(request.action(), Some(Action::Video { .. })));
    assert!(request.is_background() && job_operation(&request).is_none());
}

/// The deployment `tests/deployments/handler-trap`, whose chat endpoint traps on a request
/// that names `trap` and asks for more bytes of every other.
fn handler_trap() -> proto::config::Package {
    proto::config::Package {
        directory: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/deployments/handler-trap")
            .to_string_lossy()
            .into_owned(),
        digest: String::new(),
        kernels: proto::config::Kernels::new(),
    }
}

/// A complete chat request whose body is `content`.
fn chat(content: &str) -> Vec<u8> {
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{content}"}}]}}"#);
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// Whether the instance accepted `bytes` as a complete request to compute: the built-in chat
/// endpoint does, the deployment's asks for more bytes.
fn computes(pooled: &mut PooledHandler<'_>, bytes: &[u8]) -> bool {
    match pooled.get_mut().unwrap().accept(bytes) {
        Ok(handlers::AcceptedFrame::Compute { .. }) => true,
        Ok(handlers::AcceptedFrame::NeedMore) => false,
        other => panic!("a complete chat request is computed or held, not {other:?}"),
    }
}

/// A deployment handler that faulted in one instance of the program serves no later call of
/// any instance: neither one idle in the pool when it faulted nor one built after.
#[test]
fn a_handler_that_faulted_in_one_instance_serves_no_instance_after() {
    let builtins = testkit::serving::launch().engine_config.builtins;
    let deployment = handler_trap();
    let pool = HandlerPool::new(
        std::sync::Arc::new(crate::stats::Store::new()),
        std::sync::Arc::new(registry::Unreachable),
    );
    let checkout = || {
        // The built-in chat endpoint computes a request only for a model the engine serves.
        let context = handlers::HandlerContext {
            models: vec!["m".to_owned()],
            ..handlers::HandlerContext::default()
        };
        pool.checkout(&builtins, Some(&deployment), context)
            .expect("an instance of the program")
    };

    // Two instances of the program; the deployment's endpoint serves both.
    let mut faulting = checkout();
    let mut idle = checkout();
    assert!(!computes(&mut idle, &chat("hello")));

    // It traps in one, which falls back to the built-in endpoint for the same call.
    assert!(computes(&mut faulting, &chat("trap")));
    drop(faulting);
    drop(idle);

    // Every instance handed out after, both returned ones and one built on demand, is
    // served by the built-in endpoint.
    let mut instances = [checkout(), checkout(), checkout()];
    for instance in &mut instances {
        assert!(computes(instance, &chat("hello")));
    }
}
