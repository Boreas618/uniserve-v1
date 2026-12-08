//! The `span` events of the `events` table: the stages of every request and batch, which
//! stay in the rings of the processes that recorded them (`service::span`) until a query reads
//! them.
//!
//! A query whose `kind` condition admits `span` (or that states none) has the store read them
//! through its [`Source`], which the leader sets while its deployment serves: every replica's
//! engine reads its processes' rings and every node's daemon its own and its Storage Server's
//! ([`Leader::spans`](crate::leader::Leader::spans)), and each span becomes one event
//! ([`event`]). Only the spans that ended within `profiling_config.span_window` before the query
//! are read. The rows are the query's own: nothing is appended to the table, so an SSE stream
//! of `events` carries none.
//!
//! A span's labels are where it ran: `process` (`daemon`, `handler`, `scheduler`, `worker`,
//! `storage`), the `replica` of an engine's, the `host` of a daemon's or a Storage Server's, a
//! scheduler's `scheduler`, and a worker's `group` and `rank`. Its fields are `start` and `end`
//! (nanoseconds since the Unix epoch on the host clock), the `request` (the trace id the daemon
//! gave the request, [`next_trace`]) or the `batch` (`<epoch>.<batch id>`, which names one batch
//! in the deployment), its `stage`, and the `bytes` a stage moved.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use futures::future::BoxFuture;
use service::span::{Label, Name, Process, Span};

use super::{Event, Fields, Kind, Labels};

/// What reads a deployment's spans from its processes' rings.
pub(crate) trait Source: Send + Sync {
    /// The spans the deployment's processes keep that ended within its window, as events.
    fn read(&self) -> BoxFuture<'static, Vec<Event>>;
}

/// Where a process that recorded spans runs, as the reader that gathered them knows it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Place<'a> {
    /// The replica whose engine recorded them.
    pub(crate) replica: Option<usize>,
    /// The epoch that engine executes, which qualifies its batch ids.
    pub(crate) epoch: Option<u64>,
    /// The node of a daemon's or a Storage Server's spans.
    pub(crate) host: Option<&'a str>,
}

/// The event of `span`, which a process at `place` recorded, under configuration revision
/// `revision`. Its time is the span's start.
pub(crate) fn event(span: &Span, place: Place<'_>, revision: u64) -> Event {
    let mut labels = Labels::new();
    labels.insert("process".to_owned(), span.process.name().to_owned());
    if let Some(replica) = place.replica {
        labels.insert("replica".to_owned(), replica.to_string());
    }
    if let Some(host) = place.host {
        labels.insert("host".to_owned(), host.to_owned());
    }
    match span.label {
        Label::None => {}
        Label::Worker { group, rank } => {
            labels.insert("group".to_owned(), group.to_string());
            labels.insert("rank".to_owned(), rank.to_string());
        }
        Label::Scheduler(scheduler) => {
            labels.insert("scheduler".to_owned(), scheduler.to_string());
        }
    }

    let mut fields = Fields::new();
    fields.insert("start".to_owned(), span.start.to_string().into());
    fields.insert("end".to_owned(), span.end.to_string().into());
    if let Some(request) = span.request {
        fields.insert("request".to_owned(), request.to_string().into());
    }
    if let Some(batch) = span.batch {
        let batch = match place.epoch {
            Some(epoch) => format!("{epoch}.{batch}"),
            None => batch.to_string(),
        };
        fields.insert("batch".to_owned(), batch.into());
    }
    // The Storage Server numbers a question or a request with its session ([`service::span::pool_id`]):
    // `<session>.<number>`, as a batch is qualified by its epoch.
    let pooled = |id: u64| match span.process {
        Process::Storage => format!("{}.{}", id >> 32, id & 0xffff_ffff),
        _ => id.to_string(),
    };
    if let Some(question) = span.question {
        fields.insert("question".to_owned(), pooled(question).into());
    }
    if let Some(submission) = span.submission {
        fields.insert("submission".to_owned(), pooled(submission).into());
    }
    match &span.name {
        Name::Stage(stage) => {
            fields.insert("stage".to_owned(), stage.clone().into());
        }
    }
    if let Some(bytes) = span.bytes {
        fields.insert("bytes".to_owned(), bytes.to_string().into());
    }

    Event {
        id: 0,
        time: SystemTime::UNIX_EPOCH + Duration::from_nanos(span.start),
        kind: Kind::Span,
        labels,
        fields,
        revision,
    }
}

/// The start of `window` before `now`, in nanoseconds since the Unix epoch: a read of spans
/// leaves out each span that ended before it.
pub(crate) fn since(now: SystemTime, window: Duration) -> u64 {
    now.checked_sub(window)
        .unwrap_or(SystemTime::UNIX_EPOCH)
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// The trace id of the next request the daemon receives: the daemon's start second in the high
/// 24 of the 48 bits a span names, and a count in the low 24, so the ids of one daemon's life
/// are distinct and apart from those an earlier daemon gave. Never 0, which names a request
/// nothing traces.
pub(crate) fn next_trace() -> u64 {
    static NEXT: LazyLock<AtomicU64> = LazyLock::new(|| {
        let seconds = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        // Mix the PID into the high 24-bit seed so rapid daemon restarts within the same wall
        // second start in disjoint trace-id ranges.
        let seed = (seconds ^ u64::from(std::process::id()).wrapping_mul(0x9e37_79b9)) & 0xff_ffff;
        AtomicU64::new(seed << 24)
    });
    loop {
        let trace = NEXT.fetch_add(1, Ordering::Relaxed) % service::span::IDS;
        if trace != 0 {
            return trace;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use service::span::Process;

    use super::super::{Retention, Store, System};
    use super::*;

    fn span(process: Process, label: Label, name: Name, start: u64) -> Span {
        Span {
            start,
            end: start + 10,
            process,
            label,
            name,
            request: None,
            batch: None,
            question: None,
            submission: None,
            bytes: None,
        }
    }

    fn stage(name: &str) -> Name {
        Name::Stage(name.to_owned())
    }

    /// A worker's span is labelled with its replica, group and rank, and its batch is qualified
    /// by its epoch; a Storage Server's names its host and states its bytes.
    #[test]
    fn a_span_is_labelled_by_where_it_ran() {
        let launch = Span {
            batch: Some(41),
            ..span(
                Process::Worker,
                Label::Worker { group: 1, rank: 3 },
                stage("launch"),
                1_000,
            )
        };
        let place = Place {
            replica: Some(2),
            epoch: Some(7),
            host: None,
        };
        let event = event(&launch, place, 5);

        let label = |key: &str| event.labels.get(key).map(String::as_str);
        assert_eq!(label("process"), Some("worker"));
        assert_eq!(label("replica"), Some("2"));
        assert_eq!((label("group"), label("rank")), (Some("1"), Some("3")));
        let field = |key: &str| event.fields.get(key).and_then(|value| value.as_str());
        assert_eq!((field("start"), field("end")), (Some("1000"), Some("1010")));
        assert_eq!(field("batch"), Some("7.41"));
        assert_eq!(field("stage"), Some("launch"));
        assert_eq!(field("request"), None);
        assert_eq!(event.kind, Kind::Span);
        assert_eq!(event.revision, 5);

        let handoff = Span {
            request: Some(9),
            bytes: Some(4096),
            ..span(Process::Storage, Label::None, stage("handoff"), 2_000)
        };
        let place = Place {
            host: Some("node-1"),
            ..Place::default()
        };
        let event = super::event(&handoff, place, 5);
        assert_eq!(event.labels.get("host").map(String::as_str), Some("node-1"));
        assert_eq!(event.fields.get("bytes"), Some(&"4096".into()));
        assert_eq!(event.fields.get("request"), Some(&"9".into()));
        assert_eq!(event.fields.get("stage"), Some(&"handoff".into()));
    }

    /// A buffer pool's question names its session and number on the Storage Server's side, and
    /// its plain number on the scheduler's that answered it, so the two join by the number; a
    /// request held in the pool names its session and number.
    #[test]
    fn a_pool_question_and_its_answer_name_the_question() {
        let pooled = |stage_name: &str, question: Option<u64>, submission: Option<u64>| Span {
            question,
            submission,
            bytes: Some(1 << 20),
            ..span(Process::Storage, Label::None, stage(stage_name), 3_000)
        };
        let field = |span: &Span, key: &str| {
            let event = super::event(span, Place::default(), 1);
            event
                .fields
                .get(key)
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        };

        let asked = pooled("question", Some(service::span::pool_id(3, 17)), None);
        assert_eq!(field(&asked, "question").as_deref(), Some("3.17"));
        assert_eq!(field(&asked, "bytes").as_deref(), Some("1048576"));
        assert_eq!(field(&asked, "request"), None);

        let answer = Span {
            question: Some(17),
            ..span(
                Process::Scheduler,
                Label::Scheduler(0),
                stage("answer"),
                3_002,
            )
        };
        assert_eq!(field(&answer, "question").as_deref(), Some("17"));

        let held = pooled("held", None, Some(service::span::pool_id(3, 40)));
        assert_eq!(field(&held, "submission").as_deref(), Some("3.40"));
        assert_eq!(field(&held, "question"), None);
    }

    /// A read's window starts its length before now, and at the Unix epoch when it is longer
    /// than the time since.
    #[test]
    fn a_window_starts_its_length_before_now() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        assert_eq!(since(now, Duration::from_secs(10)), 90_000_000_000);
        assert_eq!(since(now, Duration::from_secs(1_000)), 0);
    }

    /// The spans a source reads, as the leader's does.
    struct Fixed {
        events: Vec<Event>,
        reads: AtomicUsize,
    }

    impl Source for Fixed {
        fn read(&self) -> BoxFuture<'static, Vec<Event>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let events = self.events.clone();
            Box::pin(async move { events })
        }
    }

    /// A query of `span` events reads them through the store's source beside the rows it
    /// holds; a query of another kind reads none. The timeline's selection of a request (its
    /// own spans, its membership records and the spans of its batches) selects them by SQL.
    #[tokio::test]
    async fn a_span_query_reads_the_deployment_s_spans_by_sql() {
        let store = Store::new(Arc::new(System), Retention::default()).unwrap();
        store.append(Kind::Log, Labels::new(), Fields::new(), 1);

        let at = |process, label, name, start| span(process, label, name, start);
        let worker = Label::Worker { group: 0, rank: 0 };
        let spans = [
            Span {
                request: Some(9),
                ..at(Process::Handler, Label::None, stage("tokenize"), 100)
            },
            Span {
                request: Some(9),
                batch: Some(41),
                ..at(Process::Scheduler, Label::Scheduler(0), stage("batch"), 200)
            },
            Span {
                request: Some(8),
                batch: Some(41),
                ..at(Process::Scheduler, Label::Scheduler(0), stage("batch"), 200)
            },
            Span {
                batch: Some(41),
                ..at(Process::Worker, worker, stage("launch"), 300)
            },
            Span {
                batch: Some(42),
                ..at(Process::Worker, worker, stage("launch"), 400)
            },
        ];
        let place = Place {
            replica: Some(0),
            epoch: Some(3),
            host: None,
        };
        let source = Arc::new(Fixed {
            events: spans.iter().map(|span| event(span, place, 1)).collect(),
            reads: AtomicUsize::new(0),
        });
        store.read_spans(Some(Arc::clone(&source) as Arc<dyn Source>));

        let rows = |kinds: &'static [&'static str]| {
            let store = store.clone();
            async move {
                let kinds: Vec<String> = kinds.iter().map(|s| (*s).to_owned()).collect();
                let mut cursor = store.cursor("events", &kinds).await.unwrap();
                let bytes = cursor.fetch(usize::MAX, usize::MAX);
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                json.as_array().unwrap().clone()
            }
        };
        assert_eq!(rows(&["log"]).await.len(), 1);
        assert_eq!(source.reads.load(Ordering::Relaxed), 0);
        assert_eq!(rows(&[]).await.len(), 6);

        let all_spans = rows(&["span"]).await;
        let batches: std::collections::HashSet<String> = all_spans
            .iter()
            .filter(|row| row["fields"]["request"].as_str() == Some("9"))
            .filter_map(|row| row["fields"]["batch"].as_str().map(str::to_owned))
            .collect();
        let mut request: Vec<&serde_json::Value> = all_spans
            .iter()
            .filter(|row| {
                let req = row["fields"]["request"].as_str();
                let batch = row["fields"]["batch"].as_str();
                req == Some("9") || (req.is_none() && batch.is_some_and(|b| batches.contains(b)))
            })
            .collect();
        request.sort_by_key(|row| {
            row["fields"]["start"]
                .as_str()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
        });
        let read: Vec<(String, Option<String>)> = request
            .iter()
            .map(|row| {
                (
                    row["fields"]["stage"].as_str().unwrap().to_owned(),
                    row["fields"]["batch"].as_str().map(str::to_owned),
                )
            })
            .collect();
        assert_eq!(
            read,
            [
                ("tokenize".to_owned(), None),
                ("batch".to_owned(), Some("3.41".to_owned())),
                ("launch".to_owned(), Some("3.41".to_owned())),
            ]
        );

        // Without a source, nothing is read.
        store.read_spans(None);
        assert_eq!(rows(&["span"]).await.len(), 0);
    }
}
