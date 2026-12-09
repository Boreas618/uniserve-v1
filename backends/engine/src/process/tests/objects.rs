//! The services every host of the engine process lends a package through its object table: the
//! base's clock, the deployment's time series and outbound connections, reached as a package
//! reaches them, through the handles its instance is lent when it starts.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hlse::interface::Interface;
use hlse::objects::{Io, Metrics};
use proto::request::wire;
use registry::{Handle, Objects};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::process::ingress::router;
use crate::process::updates::controllers::{self, ControllerContext, SeriesReadings, SharedState};

const SECOND: u64 = 1_000_000_000;

/// The object table of each host whose packages the process runs: the base's table, on which the
/// handler, processor, runner-policy and model hosts register their own services, and the tables
/// of a schedule on a scheduler, of a routing schedule, and of a controller lent `controller`.
fn hosts(
    store: &Arc<crate::stats::Store>,
    controller: ControllerContext,
) -> [(&'static str, Objects); 4] {
    let egress: Arc<dyn registry::Egress> = Arc::new(registry::Unreachable);
    [
        ("base", store.objects(Arc::clone(&egress))),
        (
            "schedule",
            crate::scheduler::objects(
                &crate::scheduler::Records::default(),
                store,
                Arc::clone(&egress),
            ),
        ),
        (
            "router",
            router::objects(&router::Host::default(), store, Arc::clone(&egress)),
        ),
        (
            "controller",
            controllers::objects(&SharedState::new(controller), store, egress),
        ),
    ]
}

/// Opens an instance of `objects` and enters it, as the base does before a package's code runs.
fn instance(objects: &mut Objects) {
    let instance = objects.instantiate().expect("an instance opens");
    objects.enter(instance);
}

/// Calls `method` of `interface` on `handle` with `input`, as a package's proxy does.
fn call<T: DeserializeOwned>(
    objects: &mut Objects,
    handle: Handle,
    interface: &str,
    method: u32,
    input: &impl Serialize,
) -> T {
    let input = hlse::abi::encode(input).expect("the input encodes");
    let reply = objects
        .dispatch_object(handle, interface, method, &input)
        .unwrap_or_else(|fault| panic!("{interface}.{method} faults: {fault}"))
        .unwrap_or_else(|error| panic!("{interface}.{method} fails: {error}"));
    // A reply is the method's `Result<T, String>` (`hlse::interface::output`).
    hlse::abi::decode::<Result<T, String>>(&reply)
        .expect("the reply decodes")
        .unwrap_or_else(|error| panic!("{interface}.{method} answers an error: {error}"))
}

/// The service of `interface` the base lent the current instance when it started.
fn service(objects: &Objects, interface: &str) -> Handle {
    objects
        .startup(interface)
        .unwrap_or_else(|| panic!("the host lends no {interface}"))
}

/// Every host lends the base's clock (`hlse::time::Instant::now`): nanoseconds since the UNIX
/// epoch, so that any two hosts' readings, and the wall clock read beside them, differ by no more
/// than the time the readings took.
#[test]
fn every_host_lends_the_one_clock() {
    const METRICS: &str = <dyn Metrics as Interface>::NAME;

    let store = Arc::new(crate::stats::Store::new());
    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the wall clock is past the UNIX epoch");
    let readings: Vec<(&str, u64)> = hosts(&store, ControllerContext::default())
        .into_iter()
        .map(|(host, mut objects)| {
            instance(&mut objects);
            let metrics = service(&objects, METRICS);
            // `Metrics::now` is method 8 (`hlse::objects::Metrics`).
            (host, call::<u64>(&mut objects, metrics, METRICS, 8, &()))
        })
        .collect();
    let after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the wall clock is past the UNIX epoch");

    // The base's clock is the wall clock read once per process and advanced by the monotonic
    // clock: a second covers the wall clock's slew since then within a test's run.
    let earliest = u64::try_from(before.as_nanos()).unwrap_or(u64::MAX) - SECOND;
    let latest = u64::try_from(after.as_nanos()).unwrap_or(u64::MAX) + SECOND;
    for (host, now) in &readings {
        assert!(
            (earliest..=latest).contains(now),
            "the {host} host's clock reads {now}, outside [{earliest}, {latest}]"
        );
    }
}

/// Every host lends outbound connections (`hlse::base::connect`): a package of any interface
/// dials through the same service, which the process's link to its daemon carries.
#[test]
fn every_host_lends_outbound_connections() {
    const IO: &str = <dyn Io as Interface>::NAME;

    let store = Arc::new(crate::stats::Store::new());
    for (host, mut objects) in hosts(&store, ControllerContext::default()) {
        instance(&mut objects);
        assert!(
            objects.startup(IO).is_some(),
            "the {host} host lends no {IO}"
        );
    }
}

/// Every host lends the deployment's series the leader daemon handed the process, each reading
/// over the window it asks; a controller reads a name its call lends as the call lends it.
#[test]
fn every_host_reads_the_deployments_series_over_its_window() {
    const METRICS: &str = <dyn Metrics as Interface>::NAME;
    // A name no other test of the process feeds: the store is the process's.
    const TOKENS: &str = "process_tests_every_host_tokens";
    const JUDGED: &str = "process_tests_every_host_judged";

    let store = Arc::new(crate::stats::Store::new());
    let now_u64 = registry::clock::now();
    let now = i64::try_from(now_u64).expect("the clock fits");
    let ago = |seconds: i64| now - seconds * i64::try_from(SECOND).unwrap_or(i64::MAX);
    let counter = |name: &str, buckets: &[(i64, f64)]| wire::SeriesMetric {
        name: name.to_owned(),
        instrument: wire::Instrument::Counter.into(),
        buckets: buckets
            .iter()
            .map(|(start, value)| wire::SeriesBucket {
                start_ns: *start,
                value: Some(wire::series_bucket::Value::Number(*value)),
            })
            .collect(),
    };
    store.feed(
        wire::Series {
            id: 0,
            metrics: vec![
                counter(TOKENS, &[(ago(40), 100.0), (ago(8), 10.0), (ago(2), 7.0)]),
                counter(JUDGED, &[(ago(2), 1.0)]),
            ],
        },
        now_u64,
    );

    let lent = ControllerContext {
        series: [(JUDGED.to_owned(), SeriesReadings::from_samples(&[5.0]))].into(),
        ..ControllerContext::default()
    };
    let window = |seconds: u64| Duration::from_secs(seconds).as_nanos() as u64;
    for (host, mut objects) in hosts(&store, lent) {
        instance(&mut objects);
        let metrics = service(&objects, METRICS);
        let tokens: Handle = call(&mut objects, metrics, METRICS, 0, &(TOKENS,));

        // `Metrics::sum` is method 4 (`hlse::objects::Metrics`).
        let sums = [5, 10, 60]
            .map(|seconds| call::<f64>(&mut objects, tokens, METRICS, 4, &(window(seconds),)));
        assert_eq!(sums, [7.0, 17.0, 117.0], "the {host} host's sums");

        let judged: Handle = call(&mut objects, metrics, METRICS, 0, &(JUDGED,));
        let sum = call::<f64>(&mut objects, judged, METRICS, 4, &(window(10),));
        let expected = if host == "controller" { 5.0 } else { 1.0 };
        assert_eq!(sum, expected, "the {host} host's sum of {JUDGED}");
    }
}
