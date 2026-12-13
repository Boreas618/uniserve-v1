use super::*;
use hlse_core::updater::WHOLE;

/// An epoch update that moves a deployment entirely from `HOST` to a disjoint `OTHER` host
/// spawns the target on `OTHER` carrying `weight_peers`, claims storage on both hosts, promotes
/// `OTHER` and drains/stops `HOST`, and at commit retires the old epoch on both hosts (with empty
/// scopes on `HOST`, allowing its GPUs to be released).
#[test]
fn an_epoch_update_moves_a_deployment_to_another_host_and_retires_the_old_host() {
    let mut deployment = Deployment::new(Refusals::default());
    let group = &mut deployment.target.engine.parallel.worker_groups[0];
    group.ranks = [OTHER, OTHER]
        .iter()
        .enumerate()
        .map(|(rank, host)| proto::config::WorkerRank {
            host: (*host).to_owned(),
            device: proto::config::RankDevice::cuda(rank as u32),
        })
        .collect();
    deployment.target.engine.parallel.engine_host = OTHER.to_owned();

    let serving_nodes = vec![update::node(
        HOST.to_owned(),
        0,
        PREVIOUS,
        PREVIOUS,
        scopes(0..2),
        deployment.layout(),
        SERVING,
    )];
    let mut target = target_launch(OTHER, 0, SPAWNED);
    target.engine_config = deployment.target.engine.clone();
    target.weight_peers = vec!["10.0.0.1:41001".to_owned()];

    let switch = deployment.switch(vec![(target, Vec::new())]);
    let update = deployment.epoch_over(1, serving_nodes, switch, LONG);
    deployment.apply(update);

    let spawns = deployment.engines.spawns();
    assert_eq!(spawns.len(), 1);
    assert_eq!(spawns[0].host, OTHER);
    assert_eq!(spawns[0].generation, SPAWNED);
    let launched: proto::config::EngineArgs =
        serde_json::from_slice(&spawns[0].launch).expect("spawn carries EngineArgs");
    assert_eq!(launched.weight_peers, vec!["10.0.0.1:41001".to_owned()]);

    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["drain"]);
    assert_eq!(deployment.status()["phase"], "trial");

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.stopped(), vec![Some(PREVIOUS)]);
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Serving);
    assert_eq!(deployment.record(SERVING).status, CoreEpochStatus::Released);

    let retired: Vec<_> = deployment
        .engines
        .claims()
        .iter()
        .filter(|claim| claim.retire == [SERVING])
        .map(|claim| (claim.host.clone(), claim.scopes.clone()))
        .collect();
    assert_eq!(
        retired,
        vec![
            (HOST.to_owned(), Vec::new()),
            (OTHER.to_owned(), target_scopes(0..2)),
        ]
    );
}

/// The storage scopes a target engine claims on a host holding `ranks` of `model`: each rank's
/// model scope followed by the host's shadow baseline scope at its first rank.
fn target_scopes(ranks: std::ops::Range<u32>) -> Vec<process::Scope> {
    let first = ranks.start;
    let mut claimed = scopes(ranks);
    if !claimed.is_empty() {
        claimed.push(process::Scope {
            group: proto::SANITIZER_BASELINE_GROUP.to_owned(),
            rank: first,
        });
    }
    claimed
}

/// The epoch form covers every node of both epochs: a target whose world
/// spans two hosts starts one engine on each, its scheduler node inheriting
/// the world's sockets, every node claims the target's storage, every target
/// is promoted and every serving engine on every node drained.
#[test]
fn an_epoch_update_covers_every_node_of_both_epochs() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.serve(SECOND);
    // Both epochs place their group's ranks 0 and 1 on HOST, 2 and 3 on OTHER.
    let group = &mut deployment.target.engine.parallel.worker_groups[0];
    group.ranks = [HOST, HOST, OTHER, OTHER]
        .iter()
        .enumerate()
        .map(|(rank, host)| proto::config::WorkerRank {
            host: (*host).to_owned(),
            device: proto::config::RankDevice::cuda(rank as u32 % 2),
        })
        .collect();
    let nodes = vec![
        update::node(
            HOST.to_owned(),
            0,
            PREVIOUS,
            PREVIOUS,
            scopes(0..2),
            deployment.layout(),
            SERVING,
        ),
        update::node(
            OTHER.to_owned(),
            2,
            SECOND,
            PREVIOUS,
            scopes(2..4),
            deployment.layout(),
            SERVING,
        ),
    ];
    let switch = deployment.switch(vec![
        (target_launch(HOST, 0, SPAWNED), vec![1, 2]),
        (target_launch(OTHER, 2, SPAWNED_PEER), Vec::new()),
    ]);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);

    let spawns = deployment.engines.spawns();
    let spawned: Vec<_> = spawns
        .iter()
        .map(|spawn| {
            (
                spawn.host.as_str(),
                spawn.rank,
                spawn.generation,
                spawn.inherit.clone(),
            )
        })
        .collect();
    assert_eq!(
        spawned,
        [
            (HOST, 0, SPAWNED, vec![1, 2]),
            (OTHER, 2, SPAWNED_PEER, Vec::new())
        ]
    );
    let claimed: Vec<_> = deployment
        .engines
        .claims()
        .iter()
        .map(|claim| (claim.host.clone(), claim.epoch, claim.scopes[0].rank))
        .collect();
    assert_eq!(
        claimed,
        [(HOST.to_owned(), TARGET, 0), (OTHER.to_owned(), TARGET, 2)]
    );
    for target in [SPAWNED, SPAWNED_PEER] {
        assert_eq!(names(&deployment.engines.received(target)), ["promote"]);
    }
    for serving in [PREVIOUS, SECOND] {
        assert_eq!(names(&deployment.engines.received(serving)), ["drain"]);
    }
    assert_eq!(deployment.status()["phase"], "trial");

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.stopped(), vec![Some(PREVIOUS), Some(SECOND)]);
    // The commit's claims state the scopes the target's workers retain
    // their tensors under, so the target keeps them as the serving epoch
    // retires.
    let retired: Vec<_> = deployment
        .engines
        .claims()
        .iter()
        .filter(|claim| claim.retire == [SERVING])
        .map(|claim| (claim.host.clone(), claim.scopes.clone()))
        .collect();
    assert_eq!(
        retired,
        [
            (HOST.to_owned(), target_scopes(0..2)),
            (OTHER.to_owned(), target_scopes(2..4))
        ]
    );
}

/// A commit publishes the target at every node that claimed it, before any
/// node retires the previous epoch: a target that places ranks on a node the
/// serving epoch does not use is claimed and published there too. Nothing is
/// published while the target is on trial, and a rollback publishes nothing.
#[test]
fn a_commit_publishes_the_target_at_every_node_that_claimed_it() {
    let start = |deployment: &mut Deployment| {
        let nodes = deployment.nodes(1);
        let switch = deployment.switch(vec![
            (target_launch(HOST, 0, SPAWNED), Vec::new()),
            (target_launch(OTHER, 2, SPAWNED_PEER), Vec::new()),
        ]);
        let update = deployment.epoch_over(1, nodes, switch, LONG);
        deployment.apply(update);
        assert_eq!(deployment.status()["phase"], "trial");
    };

    let mut deployment = Deployment::new(Refusals::default());
    start(&mut deployment);
    let claimed: Vec<_> = deployment
        .engines
        .claims()
        .iter()
        .map(|claim| (claim.host.clone(), claim.epoch))
        .collect();
    assert_eq!(
        claimed,
        [(HOST.to_owned(), TARGET), (OTHER.to_owned(), TARGET)]
    );
    assert!(deployment.engines.publications().is_empty());

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    let requests = deployment.engines.requests();
    let published: Vec<_> = requests
        .iter()
        .filter_map(|kind| match kind {
            process::request::Kind::PublishEpochs(publish) => {
                Some((publish.host.as_str(), publish.epochs.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(published, [(HOST, vec![TARGET]), (OTHER, vec![TARGET])]);
    let last_published = requests
        .iter()
        .rposition(|kind| matches!(kind, process::request::Kind::PublishEpochs(_)))
        .expect("the commit published the target");
    let first_retired = requests
        .iter()
        .position(|kind| {
            matches!(kind, process::request::Kind::Claim(claim) if claim.retire == [SERVING])
        })
        .expect("the commit retired the previous epoch");
    assert!(
        last_published < first_retired,
        "a node retired the previous epoch before every node published the target: {requests:?}"
    );

    let mut deployment = Deployment::new(Refusals::default());
    start(&mut deployment);
    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert!(deployment.engines.publications().is_empty());
}

/// The two epochs need not have as many replicas: two serving replicas move
/// to one target engine, both drained once it serves.
#[test]
fn an_epoch_update_moves_two_replicas_to_one() {
    let mut deployment = Deployment::new(Refusals::default());
    let nodes = deployment.nodes(2);
    let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
    deployment.across_layouts(&mut switch);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);

    assert_eq!(deployment.engines.spawns().len(), 1);
    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);
    for serving in [PREVIOUS, SECOND] {
        assert_eq!(names(&deployment.engines.received(serving)), ["drain"]);
    }
    assert_eq!(
        deployment.status()["engines"],
        serde_json::json!({ "serving": 2, "target": 1 })
    );
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
}

/// An epoch update that moves one replica leaves the other serving its epoch: only the moved
/// replica's engine drains and, at the commit, stops; the commit retires no epoch the other still
/// executes, and it claims that epoch again with the other replica's scopes while ending the moved
/// replica's; a rollback claims the epoch with both replicas' scopes.
#[test]
fn an_epoch_update_moves_one_replica_and_the_other_serves_on() {
    let moving = |deployment: &mut Deployment| {
        let mut nodes = deployment.nodes(2);
        let staying = nodes.pop().expect("two serving engines");
        let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
        switch.bystanders = vec![staying];
        let update = deployment.epoch_over(1, nodes, switch, LONG);
        deployment.apply(update);
        assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["drain"]);
        assert!(deployment.engines.received(SECOND).is_empty());
        assert_eq!(deployment.status()["phase"], "trial");
    };

    let mut deployment = Deployment::new(Refusals::default());
    moving(&mut deployment);
    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.stopped(), vec![Some(PREVIOUS)]);
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Serving);
    assert_eq!(
        deployment.record(SERVING).status,
        CoreEpochStatus::Serving,
        "an epoch another replica still serves stays serving"
    );
    let claims = deployment.engines.claims();
    assert!(
        claims.iter().all(|claim| !claim.retire.contains(&SERVING)),
        "the epoch another replica executes is retired: {claims:?}"
    );
    let serving: Vec<_> = claims
        .iter()
        .filter(|claim| claim.epoch == SERVING)
        .map(|claim| (claim.scopes.clone(), claim.release.clone()))
        .collect();
    assert_eq!(serving, [(scopes(1..2), scopes(0..1))]);

    let mut deployment = Deployment::new(Refusals::default());
    moving(&mut deployment);
    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    let claims = deployment.engines.claims();
    let kept: Vec<_> = claims
        .iter()
        .filter(|claim| claim.epoch == SERVING && claim.retire.contains(&TARGET))
        .map(|claim| claim.scopes.clone())
        .collect();
    assert_eq!(kept, [scopes(0..2)]);
}

/// An epoch change to another number of replicas moves every replica, whichever side has more
/// (N → 1, 1 → N, N → M): every target replica starts and is promoted, and once the targets serve
/// every serving engine drains, completely when the target's model files process requests
/// otherwise. Every drained serving engine stays parked through the trial; the commit stops each
/// and retires the previous epoch, which no replica serves any longer; a rollback promotes every
/// parked serving engine again, then drains and stops every target and retires the target epoch,
/// the previous epoch keeping every replica's scopes.
#[test]
fn a_change_of_the_replica_count_moves_every_replica() {
    // Four independent replicas to one expert union of another model, as the drain is complete
    // then; one replica to four; three to two.
    for (serving, targets, complete) in [(4, 1, true), (1, 4, false), (3, 2, false)] {
        for commit in [true, false] {
            let case = format!("{serving} → {targets} replicas, commit: {commit}");
            let mut deployment = Deployment::new(Refusals::default());
            let replicas = deployment.serving_replicas(serving);
            let launches = deployment.target_replicas(targets);
            let update = deployment.change(1, replicas, launches, complete);
            deployment.apply(update);

            let previous: Vec<u64> = (0..serving).map(|i| PREVIOUS + u64::from(i)).collect();
            let started: Vec<u64> = (0..targets).map(|j| SPAWNED + u64::from(j)).collect();
            let spawned: Vec<u64> = deployment
                .engines
                .spawns()
                .iter()
                .map(|spawn| spawn.generation)
                .collect();
            assert_eq!(spawned, started, "{case}");
            for target in &started {
                assert_eq!(
                    names(&deployment.engines.received(*target)),
                    ["promote"],
                    "{case}"
                );
            }
            for engine in &previous {
                assert_eq!(
                    deployment.engines.received(*engine),
                    [command::Kind::Drain(process::Drain {
                        epoch: SERVING,
                        shrink: false,
                        complete,
                        lend: true,
                    })],
                    "{case}: engine {engine}"
                );
            }
            assert_eq!(
                deployment.status()["engines"],
                serde_json::json!({ "serving": serving, "target": targets }),
                "{case}"
            );
            assert_eq!(deployment.status()["phase"], "trial", "{case}");
            assert_eq!(*deployment.epochs.served().borrow(), TARGET, "{case}");

            if commit {
                assert!(deployment.updater.commit().is_some());
                deployment.run();
                assert_eq!(deployment.status()["phase"], "committed", "{case}");
                let stopped: Vec<Option<u64>> = previous.iter().copied().map(Some).collect();
                assert_eq!(deployment.stopped(), stopped, "{case}");
                let claims = deployment.engines.claims();
                assert!(
                    claims
                        .iter()
                        .any(|claim| claim.epoch == TARGET && claim.retire == [SERVING]),
                    "{case}: the commit retires the previous epoch: {claims:?}"
                );
                assert!(
                    claims.iter().all(|claim| claim.epoch != SERVING),
                    "{case}: no replica keeps the previous epoch: {claims:?}"
                );
                assert_eq!(
                    deployment.epochs.serving().map(|(epoch, _)| epoch.number()),
                    Some(TARGET),
                    "{case}"
                );
            } else {
                deployment
                    .updater
                    .rollback(decision("the target responds worse"))
                    .expect("an update is on trial");
                deployment.run();
                // Each previous engine, parked on trial, is promoted again: none is started anew.
                assert!(deployment.updater.relaunches().is_empty(), "{case}");
                assert_eq!(deployment.status()["phase"], "rolled_back", "{case}");
                assert_eq!(*deployment.epochs.served().borrow(), SERVING, "{case}");
                // Each previous engine serves again and grows into what the targets' release
                // freed.
                for engine in &previous {
                    assert_eq!(
                        names(&deployment.engines.received(*engine)),
                        ["drain", "promote", "grow"],
                        "{case}: engine {engine}"
                    );
                }
                for target in &started {
                    assert_eq!(
                        names(&deployment.engines.received(*target)),
                        ["promote", "drain"],
                        "{case}: target {target}"
                    );
                }
                let stopped: Vec<Option<u64>> = started.iter().copied().map(Some).collect();
                assert_eq!(deployment.stopped(), stopped, "{case}");
                let retiring = deployment
                    .engines
                    .claims()
                    .pop()
                    .expect("the rollback's claim");
                assert_eq!(
                    (retiring.epoch, retiring.scopes, retiring.retire),
                    (SERVING, scopes(0..serving), vec![TARGET]),
                    "{case}"
                );
            }
        }
    }
}

/// A target of as many replicas as the deployment's pairs each target replica with the serving
/// replica of its index and moves only the replicas whose launch it touches: the target of the
/// touched replica alone starts, that replica's engine drains, and the other's serves on,
/// commanded nothing, its epoch kept rather than retired at the commit.
#[test]
fn a_target_of_as_many_replicas_moves_the_replicas_it_touches() {
    let mut deployment = Deployment::new(Refusals::default());
    let replicas = deployment.serving_replicas(2);
    let mut launches = deployment.target_replicas(2);
    // Target replica 1 holds another slot count, which its build part states.
    let touched = &mut launches[1].engine_config;
    touched.max_running_requests = touched
        .max_running_requests
        .checked_add(1)
        .expect("a slot count below the maximum");
    let update = deployment.change(1, replicas, launches, false);
    deployment.apply(update);

    let spawned: Vec<u64> = deployment
        .engines
        .spawns()
        .iter()
        .map(|spawn| spawn.generation)
        .collect();
    assert_eq!(spawned, [SPAWNED + 1]);
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    assert_eq!(names(&deployment.engines.received(SECOND)), ["drain"]);

    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.stopped(), vec![Some(SECOND)]);
    let claims = deployment.engines.claims();
    assert!(
        claims.iter().all(|claim| !claim.retire.contains(&SERVING)),
        "the epoch the untouched replica serves is retired: {claims:?}"
    );
}

/// A replica added on another host leaves the layout of the replica already serving: the
/// serving engine, whose regions and segments the target of its layout maps, drains without
/// giving its memory back, that target is promoted without growing, and only the new replica's
/// engine, of a layout of its own, grows. The update reports no shrink.
#[test]
fn a_replica_added_beside_a_kept_layout_moves_no_memory_of_it() {
    let mut deployment = Deployment::new(Refusals::default());
    let mut switch = deployment.switch(vec![
        (target_launch(HOST, 0, SPAWNED), Vec::new()),
        (target_launch(OTHER, 1, SPAWNED_PEER), Vec::new()),
    ]);
    let added = &mut switch.launches[1].0.engine_config;
    added.max_running_requests = added
        .max_running_requests
        .checked_add(1)
        .expect("a slot count below the maximum");
    switch.target_layouts = switch
        .launches
        .iter()
        .map(|(launch, _)| launch.engine_config.layout())
        .collect();
    let nodes = deployment.nodes(1);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);

    assert_eq!(
        deployment.engines.received(SPAWNED),
        [command::Kind::Promote(process::Promote {
            recompute: false,
            grow: false,
        })]
    );
    assert_eq!(
        deployment.engines.received(SPAWNED_PEER),
        [command::Kind::Promote(process::Promote {
            recompute: false,
            grow: true,
        })]
    );
    assert_eq!(
        deployment.engines.received(PREVIOUS),
        [command::Kind::Drain(process::Drain {
            epoch: SERVING,
            shrink: false,
            complete: false,
            lend: true,
        })]
    );
    assert_eq!(deployment.status()["shrink"].as_bool(), Some(false));
}

/// The switch waits for every target before it drains: a second target that
/// is slow to serve keeps the serving engines stepping, while new requests
/// already go to the target from the first one's `Serving`.
#[test]
fn requests_go_to_the_target_from_its_first_serving() {
    let mut deployment = Deployment::new(Refusals::default());
    let switch = deployment.switch(vec![
        (target_launch(HOST, 0, SPAWNED), Vec::new()),
        (target_launch(HOST, 0, SPAWNED_PEER), Vec::new()),
    ]);
    let nodes = deployment.nodes(1);
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED_PEER).withhold();
    deployment.run();

    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    deployment.release(SPAWNED_PEER);
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["drain"]);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
}

/// A node that refuses the spawn or the claim abandons the update: the
/// serving epoch is not drained, and a target that started is stopped.
#[test]
fn a_refused_spawn_or_claim_abandons_the_update() {
    let mut deployment = Deployment::new(Refusals {
        spawn: Some("no device is free".to_owned()),
        ..Default::default()
    });
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "abandoned");
    assert_eq!(deployment.status()["failure"]["kind"], "spawn_failed");
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Released);

    let mut deployment = Deployment::new(Refusals {
        claim: Some("the Storage Server refused".to_owned()),
        ..Default::default()
    });
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["failure"]["kind"], "claim_failed");
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
    assert!(deployment.engines.received(PREVIOUS).is_empty());
    assert_eq!(*deployment.epochs.served().borrow(), 0);
}

/// A target that exits while it prepares abandons the update; the storage of the epoch it would
/// have been is retired at once, after its stop, and the serving engine grows into what that
/// freed, so no later update is left to retire it.
#[test]
fn a_target_lost_while_preparing_abandons_the_update() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.run();

    assert_eq!(deployment.status()["phase"], "abandoned");
    assert_eq!(deployment.status()["failure"]["kind"], "process_exit");
    let timeline = deployment.engines.timeline();
    assert!(seen_at(&timeline, stopping(SPAWNED)) < seen_at(&timeline, retiring(HOST, TARGET)));
    assert!(seen_at(&timeline, retiring(HOST, TARGET)) < seen_at(&timeline, grow_to(PREVIOUS)));
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["grow"]);
    assert!(deployment.updater.retiring().is_empty());
}

/// A target of the serving engine's layout that states its start opened regions of its own (its
/// model lays its pages out otherwise, a drafter's window owners added) takes the serving
/// engine's regions' memory over the switch as a target of another layout does: the serving
/// engine drains with `shrink` and the target is promoted with `grow`. A target that states it
/// maps the serving engine's regions shares them, as one of an earlier build, which states
/// nothing, does. Either target grows on each release the serving engine reports: a draining
/// engine releases its request slots' step pages whether or not it gives its regions back.
#[test]
fn a_target_of_the_same_layout_takes_the_regions_memory_only_when_its_regions_are_its_own() {
    for (shares, moves) in [(Some(false), true), (Some(true), false), (None, false)] {
        let mut deployment = Deployment::new(Refusals::default());
        deployment
            .engines
            .arm_spawned(move |engine| engine.state_shares_regions(shares));
        let update = deployment.epoch(1, LONG);
        deployment.apply(update);

        assert_eq!(
            deployment.engines.received(PREVIOUS),
            [command::Kind::Drain(process::Drain {
                epoch: SERVING,
                shrink: moves,
                complete: false,
                lend: true,
            })],
            "{shares:?}"
        );
        assert_eq!(
            deployment.engines.received(SPAWNED),
            [command::Kind::Promote(process::Promote {
                recompute: false,
                grow: moves,
            })],
            "{shares:?}"
        );
        assert_eq!(deployment.status()["shrink"].as_bool(), Some(moves));

        deployment.engines.report(PREVIOUS, shrunk(HOST));
        deployment.run();
        assert_eq!(
            names(&deployment.engines.received(SPAWNED)),
            ["promote", "grow"],
            "{shares:?}"
        );
    }
}

/// A target that exits as it starts abandons the update with a failure that names the engine's
/// exit status and the error it stated as it ended (its exit reason): what the `PUT`'s response, the
/// revision's reason and the update's `failure` state of why the update did not stand.
#[test]
fn a_target_that_exits_as_it_starts_names_its_error_in_the_failure() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    let error = "reading the launch at descriptor 92: unknown field `boundary_interval`, \
                 expected one of `max_tokens`, `block_size`";
    deployment
        .engines
        .fail(HOST, SPAWNED, "exit status: 1", error);
    deployment.updater.advance();

    let status = deployment.status();
    assert_eq!(status["phase"], "abandoned");
    assert_eq!(status["failure"]["kind"], "process_exit");
    let reason = status["failure"]["reason"]
        .as_str()
        .expect("the failure states a reason");
    assert!(
        reason.contains(&format!("launch generation {SPAWNED}"))
            && reason.contains("exit status: 1")
            && reason.ends_with(error),
        "{reason}"
    );
}

/// A rollback asked while the target prepares abandons the update.
#[test]
fn a_rollback_before_the_switch_abandons_an_epoch_update() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment
        .updater
        .rollback(decision("the wrong revision"))
        .expect("an update is in flight");
    deployment.settle();
    assert_eq!(deployment.status()["phase"], "abandoned");
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
    assert_eq!(deployment.updater.unavailable(&deployment.target), None);
}

/// A rollback asked while the previous epoch drains, before the trial began, takes effect
/// immediately without entering trial: the previous epoch is promoted again right away, new
/// requests stay on the target until its `Serving` arrives, and only then does the target drain,
/// stop, and have its storage retired.
#[test]
fn a_rollback_while_switching_promotes_the_previous_epoch_before_the_target_drains() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    deployment.entered();

    // Rollback takes effect immediately while PREVIOUS is still withholding its drain reply:
    // PREVIOUS is immediately sent `Promote`, while the target keeps serving and is not drained
    // or stopped until PREVIOUS reports `Serving`.
    deployment
        .updater
        .rollback(decision("the model no longer responds usefully"))
        .expect("an update is in flight");
    deployment.run();
    assert!(deployment.engines.stops().is_empty());
    assert_eq!(
        deployment.engines.received(PREVIOUS)[1],
        command::Kind::Promote(process::Promote {
            recompute: false,
            grow: false,
        })
    );
    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Released);

    // Releasing PREVIOUS's withheld reports (`Drained`, `Serving`) returns traffic to SERVING,
    // drains and stops SPAWNED, and retires TARGET without ever entering `trial`.
    deployment.release(PREVIOUS);
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    assert_eq!(
        deployment.engines.received(SPAWNED)[1],
        command::Kind::Drain(process::Drain {
            epoch: TARGET,
            shrink: false,
            complete: false,
            lend: true,
        })
    );
    assert_eq!(deployment.entered(), ["switching", "rolled_back"]);
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Released);
    // The target's storage is retired on the node that keeps the previous epoch.
    let retiring = deployment
        .engines
        .claims()
        .pop()
        .expect("the rollback's claim");
    assert_eq!((retiring.epoch, retiring.retire), (SERVING, vec![TARGET]));
    assert!(deployment.updater.unavailable(&deployment.target).is_some());
}

/// A rollback whose target never reports `Drained` ends once the daemon accounts that the target
/// holds no request ([`Updater::handed_back`]): the target is stopped, its storage retired, and
/// the deployment takes its next update.
#[test]
fn a_rollback_ends_on_the_targets_hand_back_without_its_drained() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    deployment.entered();
    // The target's drain never ends: none of its reports from here on reach the daemon.
    deployment.engines.engine(SPAWNED).withhold();

    deployment
        .updater
        .rollback(decision("the model no longer responds usefully"))
        .expect("an update is in flight");
    deployment.run();
    // The rollback's decision gives the target epoch up at its node, once.
    let give_ups = deployment.engines.give_ups();
    assert_eq!(give_ups.len(), 1, "{give_ups:?}");
    assert_eq!(
        (give_ups[0].host.as_str(), give_ups[0].epochs.as_slice()),
        (HOST, &[TARGET][..])
    );
    deployment.release(PREVIOUS);
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    assert_eq!(
        names(&deployment.engines.received(SPAWNED)),
        ["promote", "drain"]
    );
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    assert!(deployment.engines.stops().is_empty());

    deployment.updater.handed_back(HOST, SPAWNED);
    deployment.run();
    assert_eq!(deployment.entered(), ["switching", "rolled_back"]);
    assert_eq!(deployment.engines.give_ups().len(), 1);
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
    let retiring = deployment
        .engines
        .claims()
        .pop()
        .expect("the rollback's claim");
    assert_eq!((retiring.epoch, retiring.retire), (SERVING, vec![TARGET]));
    assert_eq!(deployment.updater.in_flight(), None);

    let next = deployment.epoch(2, LONG);
    deployment
        .updater
        .apply(next)
        .expect("the deployment takes its next update");
}

/// A report of `batches` batches of `step_us` each, one query token apiece.
fn steps(step_us: u64, batches: u64) -> SchedulerStats {
    SchedulerStats {
        batch_roundtrip_us: step_us * batches,
        batch_count: batches,
        batch_tokens: batches,
        ..Default::default()
    }
}

/// A trial begins only once the switch ended, and the trial's readings are published only for
/// an update on trial. Over the steps of an exploratory run, a serving epoch at 10666 us whose
/// target averaged 29744 us over its warm-up while both epochs stepped: the switch's steps are
/// not the trial's, and the trial publishes the target's 9829 us beside the kept side's
/// baseline. Once the trial controller rolls the update back, the status keeps the rates that
/// decided it, whatever the target computes after the decision.
#[test]
fn a_trial_publishes_its_readings_from_the_switchs_end_and_the_status_keeps_them() {
    use hlse::controller::{TRIAL_KEPT_STEP_SECONDS, TRIAL_STEP_SECONDS};

    let test_opts = |side: Option<&str>| {
        let mut extra = std::collections::BTreeMap::new();
        if let Some(s) = side {
            extra.insert("trial.side".to_owned(), s.to_owned());
        }
        hlse::options::Options {
            model: "model".to_owned(),
            max_model_len: 1024,
            max_num_batched_tokens: 1024,
            max_running_requests: 16,
            chunked_prefill_size: 1024,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
            balance_abs_threshold: hlse::options::DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: hlse::options::DEFAULT_BALANCE_REL_THRESHOLD,
            extra,
        }
    };
    let observer = Arc::new(Observer::new(Duration::from_secs(60)));
    let recorder = crate::test_support::recorder();
    let trial = |observer: &Arc<Observer>, switch: Instant| {
        let replica = TrialBaseline::new(
            Arc::clone(observer),
            TARGET,
            Some(SERVING),
            Duration::from_secs(60),
            switch,
        );
        Trial::begin(
            vec![replica],
            (0, 0),
            test_opts(None),
            test_opts(Some("kept")),
        )
        .over(recorder.clone())
    };
    let read = |name: &str| {
        recorder
            .store()
            .stats()
            .series(name)
            .window(Duration::from_secs(60))
    };
    let mut deployment = Deployment::new(Refusals::default());
    assert!(
        deployment.updater.sample_trial(1, (0, 0)).is_none(),
        "no update"
    );

    observer.record(SERVING, 0, &steps(10_666, 400));
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    // The target's first batches, while the serving epoch still steps.
    observer.record(TARGET, 0, &steps(29_744, 3));
    assert!(
        !deployment
            .updater
            .begin_trial(|switch| trial(&observer, switch)),
        "the switch has not ended"
    );
    assert!(deployment.updater.sample_trial(1, (0, 0)).is_none());

    deployment.release(SPAWNED);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
    std::thread::sleep(Duration::from_millis(2));
    assert!(
        deployment
            .updater
            .begin_trial(|switch| trial(&observer, switch))
    );
    observer.record(TARGET, 0, &steps(9_829, 400));
    deployment
        .updater
        .sample_trial(1, (0, 0))
        .expect("trial sample available");
    assert_eq!(read(TRIAL_STEP_SECONDS).count(), Some(1.0));
    let step = read(TRIAL_STEP_SECONDS).sum().expect("a step");
    assert!((step - 0.009_829).abs() < 1e-9, "{step}");
    let kept = read(TRIAL_KEPT_STEP_SECONDS).sum().expect("a baseline");
    assert!((kept - 0.010_666).abs() < 1e-9, "{kept}");
    let replica = &deployment.status()["trial"]["replicas"][0];
    assert_eq!(replica["rates"]["step_us"], 9_829.0);
    assert_eq!(replica["baseline"]["step_us"], 10_666.0);

    // Steps of 15,000 us bring the trial's average past 5% over the baseline; when the trial
    // controller selects the kept options, the daemon rolls back and preserves the reading.
    observer.record(TARGET, 0, &steps(15_000, 400));
    let _ = deployment.updater.sample_trial(1, (0, 0));
    let decided = deployment.status()["trial"]["replicas"][0]["rates"]["step_us"]
        .as_f64()
        .expect("the reading's step time");
    assert!(decided > 10_666.0 * 1.05, "{decided}");
    let failure = deployment
        .updater
        .controller_rollback(1, "trial", "step_time_regression breached".to_owned())
        .expect("controller rollback rolls back active trial");
    assert_eq!(failure.kind, FailureKind::Decision);
    assert!(failure.reason.contains("trial"), "{failure:?}");

    // The previous epoch, parked through the trial, is promoted again, and the target drains
    // beside it, faster: what decided stays what the status states, and the trial publishes
    // nothing more.
    deployment.run();
    observer.record(TARGET, 0, &steps(5_000, 4_000));
    assert!(deployment.updater.sample_trial(1, (0, 0)).is_none());
    assert_eq!(read(TRIAL_STEP_SECONDS).count(), Some(2.0));
    let status = deployment.status();
    assert_eq!(status["phase"], "rolled_back");
    assert_eq!(status["failure"]["kind"], "decision");
    let replica = &status["trial"]["replicas"][0];
    assert_eq!(replica["rates"]["step_us"], decided);
    assert_eq!(replica["baseline"]["step_us"], 10_666.0);
}

/// A target that faults on trial is stopped, not drained, and the previous
/// epoch, parked through the trial, is promoted again and serves.
#[test]
fn a_target_that_faults_on_trial_is_stopped_instead_of_drained() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);

    let fault = deployment
        .engines
        .engine(SPAWNED)
        .fault("an illegal address");
    deployment.engines.report(SPAWNED, fault);
    deployment.run();

    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "device_fault");
    assert_eq!(
        names(&deployment.engines.received(SPAWNED)),
        ["promote"],
        "a failed target is not commanded again"
    );
    assert!(deployment.engines.stops().contains(&Some(SPAWNED)));
    // It serves again, and grows into what the stopped target's release freed.
    assert_eq!(
        names(&deployment.engines.received(PREVIOUS)),
        ["drain", "promote", "grow"]
    );
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
}

/// A target lost on trial of an update whose plan does not relaunch lost targets (what the
/// serving controllers state by default) rolls the update back at once: the one start the
/// rollback asks is the previous epoch's, whose engine exited on trial, and it serves again once
/// that start ended, the target's start never asked; the update fails with the process's exit.
#[test]
fn a_target_lost_on_trial_starts_only_the_previous_epoch_again() {
    const RELAUNCHED: u64 = 12;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();

    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    deployment.relaunch(PREVIOUS, Ok(RELAUNCHED));
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    deployment.settle();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "process_exit");
    assert!(deployment.updater.relaunches().is_empty());
}

/// A target lost while the switch runs, before it served, of an update whose plan does not
/// relaunch lost targets rolls the update back at once: the serving engine serves on and no
/// start of the target is asked.
#[test]
fn a_target_lost_while_switching_rolls_the_update_back_without_starting_it_again() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.run();
    assert!(deployment.updater.relaunches().is_empty());
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "process_exit");
}

/// A target lost on trial of an update whose plan relaunches lost targets (the serving
/// controllers state `Relaunch`) is started again in its place and the trial goes on: once it
/// started, the update commits at the operator's decision onto it.
#[test]
fn a_target_lost_on_trial_starts_again_and_the_trial_goes_on() {
    const STARTED: u64 = 22;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch_losing(1, LONG, true);
    deployment.apply(update);

    deployment.engines.exit(HOST, SPAWNED, "signal: 11");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "trial");

    deployment.relaunch(SPAWNED, Ok(STARTED));
    deployment.run();
    assert_eq!(deployment.status()["phase"], "trial");
    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "committed");
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
}

/// A target lost on trial of an update whose plan relaunches lost targets, whose start in its
/// place fails, rolls the update back: the previous epoch, parked through the trial, is promoted
/// again and serves.
#[test]
fn a_target_lost_on_trial_that_does_not_start_again_rolls_the_update_back() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch_losing(1, LONG, true);
    deployment.apply(update);

    deployment.engines.exit(HOST, SPAWNED, "signal: 11");
    deployment.run();
    // A commit asked while the target starts again waits for it.
    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "trial");

    deployment.relaunch(SPAWNED, Err("no device is free"));
    deployment.run();
    assert!(deployment.updater.relaunches().is_empty());
    assert_eq!(names(&deployment.engines.received(PREVIOUS))[1], "promote");
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "process_exit");
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
}

/// A target lost while the switch runs, before it served, of an update whose plan relaunches lost
/// targets is started again in its place and the update goes on: the serving engine still
/// serves, and the switch ends once the target started again serves.
#[test]
fn a_target_lost_while_switching_starts_again_and_the_switch_goes_on() {
    const STARTED: u64 = 22;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch_losing(1, LONG, true);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();

    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    assert_ne!(*deployment.epochs.served().borrow(), TARGET);

    deployment.relaunch(SPAWNED, Ok(STARTED));
    deployment.engines.serve(STARTED);
    deployment.run();
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
}

/// A target that fails while the switch runs, before the serving engine was
/// drained, rolls back at once: the serving engine still serves, the
/// target is stopped, and the serving engine grows into what its release freed.
#[test]
fn a_target_that_fails_while_switching_leaves_the_serving_engine_serving() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();

    let fault = deployment
        .engines
        .engine(SPAWNED)
        .fault("an illegal address");
    deployment.engines.report(SPAWNED, fault);
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    // Never drained nor promoted, it only grows into what the stopped target's release freed.
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["grow"]);
    assert!(deployment.engines.stops().contains(&Some(SPAWNED)));
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
}

/// A serving engine whose regions the target maps (the target states them shared) that faults
/// while it drains rolls the update back, as a target's fault does: the fault cannot be told
/// apart from one the target's writes into the shared regions caused. Once its drain ended it is
/// promoted again, new requests return to it, and the target drains and stops.
#[test]
fn a_serving_engine_whose_regions_the_target_maps_rolls_the_update_back_when_it_faults() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .arm_spawned(|engine| engine.state_shares_regions(Some(true)));
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    let fault = deployment
        .engines
        .engine(PREVIOUS)
        .fault("an illegal address");
    deployment.engines.report(PREVIOUS, fault);
    deployment.run();
    deployment.release(PREVIOUS);
    deployment.release(PREVIOUS);

    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "device_fault");
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
}

/// A serving engine whose regions no target maps (the target states its regions its own) that
/// faults while it drains leaves the update going: its drain ends, and the update's trial begins
/// with new requests going to the target.
#[test]
fn a_serving_engine_whose_regions_no_target_maps_leaves_the_update_going_when_it_faults() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .arm_spawned(|engine| engine.state_shares_regions(Some(false)));
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);

    let fault = deployment
        .engines
        .engine(PREVIOUS)
        .fault("an illegal address");
    deployment.engines.report(PREVIOUS, fault);
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    deployment.release(PREVIOUS);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
}

/// An explicit drain fault (`FaultKind::Drain`, such as the target having no room for migrated
/// cache) during a cross-layout switch (`shares_regions = Some(false)`) must roll back
/// immediately, promote the previous engine back to serving, and allow subsequent updates.
#[test]
fn a_drain_fault_during_cross_layout_switch_rolls_back_immediately_and_unblocks_future_updates() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .arm_spawned(|engine| engine.state_shares_regions(Some(false)));
    deployment.engines.engine(PREVIOUS).withhold();
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));

    let drain_fault = proto::process::Report {
        kind: Some(proto::process::report::Kind::Fault(proto::process::Fault {
            kind: proto::process::FaultKind::Drain.into(),
            reason: "target cannot fit migrated cache".to_owned(),
            device: None,
        })),
    };
    assert_eq!(
        crate::updates::report_of(&drain_fault),
        serde_json::json!({"k": "drain_failed", "epoch": 0}),
        "convergence trace must serialize FaultKind::Drain as drain_failed to match Updater.tla"
    );

    // Old engine reports FaultKind::Drain ("target cannot fit cache") while draining across
    // non-shared regions.
    deployment.engines.report(PREVIOUS, drain_fault);
    deployment.run();
    assert!(
        names(&deployment.engines.received(PREVIOUS)).contains(&"promote"),
        "drain fault must immediately roll back and promote the previous engine: {:?}",
        names(&deployment.engines.received(PREVIOUS))
    );

    deployment.release(PREVIOUS);
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert_eq!(deployment.status()["failure"]["kind"], "drain_fault");
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    assert_eq!(deployment.engines.stops(), vec![Some(SPAWNED)]);
    assert_eq!(deployment.updater.in_flight(), None);

    // A subsequent update is accepted once the failed switch settles.
    let next = deployment.epoch(2, LONG);
    deployment.apply(next);
    assert_eq!(deployment.updater.in_flight(), Some((2, Stage::Trial)));
}

/// An epoch update on trial commits at its trial's end as a decision does: the target serves on.
#[test]
fn an_epoch_trial_commits_at_its_end() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, Duration::ZERO);
    deployment.apply(update);
    deployment.updater.conclude(1);
    deployment.run();
    assert_ne!(deployment.status()["phase"], "rolled_back");
    assert_ne!(*deployment.epochs.served().borrow(), SERVING);
}

/// The previous epoch stays parked through the trial: a rollback on trial promotes its drained
/// engine again at its own launch generation, so no start of it is asked; requests stay with the
/// target until that engine serves, then return to it, and the target drains and stops. An update
/// that commits instead stops the previous epoch's engine at the commit, and not before.
#[test]
fn a_rollback_on_trial_promotes_the_parked_previous_epoch_and_only_a_commit_stops_it() {
    let mut rolled_back = Deployment::new(Refusals::default());
    let update = rolled_back.epoch(1, LONG);
    rolled_back.apply(update);
    assert_eq!(rolled_back.updater.in_flight(), Some((1, Stage::Trial)));
    assert!(rolled_back.engines.stops().is_empty());

    // The previous engine is slow to acknowledge its promotion.
    rolled_back.engines.engine(PREVIOUS).withhold();
    rolled_back
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    rolled_back.run();
    assert!(
        rolled_back.updater.relaunches().is_empty(),
        "a start of the parked previous epoch is asked"
    );
    assert_eq!(
        rolled_back.engines.received(PREVIOUS),
        [
            command::Kind::Drain(process::Drain {
                epoch: SERVING,
                shrink: false,
                complete: false,
                lend: true,
            }),
            command::Kind::Promote(process::Promote {
                recompute: false,
                grow: false,
            }),
        ]
    );
    assert_eq!(*rolled_back.epochs.served().borrow(), TARGET);
    assert_eq!(names(&rolled_back.engines.received(SPAWNED)), ["promote"]);

    // Its `Serving` returns new requests to it, and the target drains and stops.
    rolled_back.release(PREVIOUS);
    assert_eq!(*rolled_back.epochs.served().borrow(), SERVING);
    assert_eq!(
        names(&rolled_back.engines.received(SPAWNED)),
        ["promote", "drain"]
    );
    assert_eq!(rolled_back.status()["phase"], "rolled_back");
    assert_eq!(rolled_back.stopped(), vec![Some(SPAWNED)]);

    let mut committed = Deployment::new(Refusals::default());
    let update = committed.epoch(1, LONG);
    committed.apply(update);
    assert_eq!(committed.updater.in_flight(), Some((1, Stage::Trial)));
    assert!(committed.engines.stops().is_empty());
    committed.updater.commit().expect("an update is on trial");
    committed.run();
    assert_eq!(committed.status()["phase"], "committed");
    assert_eq!(committed.stopped(), vec![Some(PREVIOUS)]);
}

/// A previous epoch's engine that exits on trial cannot be promoted: a rollback asks its owner to
/// start it again, requests stay with the target until its owner says it serves, and then the
/// target drains.
#[test]
fn a_previous_engine_that_exited_on_trial_is_started_again_for_a_rollback() {
    const RELAUNCHED: u64 = 12;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));

    deployment
        .updater
        .rollback(decision("worse"))
        .expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);

    // Its owner started it again at a new launch generation: requests return
    // to it, and the target drains.
    deployment.relaunch(PREVIOUS, Ok(RELAUNCHED));
    assert_eq!(*deployment.epochs.served().borrow(), SERVING);
    deployment.run();
    assert_eq!(
        names(&deployment.engines.received(SPAWNED)),
        ["promote", "drain"]
    );
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert!(deployment.updater.relaunches().is_empty());
}

/// A serving engine lost during the switch has nothing left to drain: the
/// switch goes on without it, and the loss is the failure domain's to
/// replace.
#[test]
fn a_serving_engine_lost_during_the_switch_is_not_drained() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    deployment.engines.start_spawned(BUILD);
    deployment.engines.engine(SPAWNED).withhold();
    deployment.run();

    deployment.engines.exit(HOST, PREVIOUS, "signal: 9");
    deployment.release(SPAWNED);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
    assert!(deployment.engines.received(PREVIOUS).is_empty());
}

// --- the updater --------------------------------------------------------------------------------

/// A standby whose failure domain was lost is promoted on its process link,
/// with no state passed to it.
#[test]
fn a_standby_is_promoted_on_its_process_link() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.serve(6);
    deployment.updater.promote(HOST, "engine", 0, 6, false);
    deployment.run();
    assert_eq!(
        deployment.engines.received(6),
        vec![command::Kind::Promote(process::Promote::default())]
    );
    assert_eq!(
        deployment.engines.engine(6).lifecycle(),
        proto::request::wire::EngineState::Serving
    );
}

/// The marks a rollback left are passed to a successor daemon and refuse the
/// same target there.
#[test]
fn the_unavailable_marks_cross_a_daemon_handover() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.generation(1, 1, LONG);
    deployment.apply(update);
    let fault = deployment.engines.engine(PREVIOUS).fault("worse");
    deployment.engines.report(PREVIOUS, fault);
    deployment.run();
    let marks = deployment.updater.unavailable_marks();
    assert_eq!(marks.len(), 1);
    let reason = marks[0].reason.clone();

    let successor = Deployment::new(Refusals::default());
    assert_eq!(successor.updater.unavailable(&deployment.target), None);
    successor.updater.adopt_records(marks);
    assert_eq!(
        successor
            .updater
            .unavailable(&deployment.target)
            .map(|mark| mark.reason),
        Some(reason)
    );
}

/// A rollback whose stop of a target is not proven, here because its node does not end it in
/// time, does not end while that target may serve on: the leader is asked to revoke it, and the
/// rollback ends, retiring the target's epoch, only once the revocation completed.
#[test]
fn a_rollback_whose_target_stop_is_unproven_ends_once_the_target_is_revoked() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
    deployment.engines.refuse(Refusals {
        stop: Some("host-0: the processes of launch generations [9] did not end".to_owned()),
        ..Refusals::default()
    });

    deployment
        .updater
        .rollback(decision("the target responds worse"))
        .expect("an update is on trial");
    deployment.run();
    // The rollback promotes the parked previous epoch and stops the target alone.
    assert_eq!(deployment.stopped(), vec![Some(SPAWNED)]);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Switching)));
    let revocations = deployment.updater.revocations();
    let launches: Vec<u64> = revocations.iter().map(|revoke| revoke.launch()).collect();
    assert_eq!(launches, [SPAWNED]);
    assert!(
        deployment
            .engines
            .claims()
            .iter()
            .all(|claim| !claim.retire.contains(&TARGET)),
        "the target's epoch is retired before the target is revoked"
    );

    for revoke in revocations {
        deployment.updater.done(|now_ns| revoke.revoked(now_ns));
    }
    deployment.run();
    assert_eq!(deployment.status()["phase"], "rolled_back");
    assert!(
        deployment
            .engines
            .claims()
            .iter()
            .any(|claim| claim.retire.contains(&TARGET)),
        "the revoked target's epoch is retired"
    );
}

/// A previous-epoch engine its owner cannot start again for a rollback is reported as such: the
/// rollback goes on without it, nothing serves its replica, no request is moved onto it, and the
/// status names its launch and why.
#[test]
fn a_previous_epoch_that_does_not_start_again_is_reported_unserved() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();
    deployment
        .updater
        .rollback(decision("worse"))
        .expect("an update is on trial");
    deployment.run();
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);

    let refusal = "the GPUs the epoch ran on are held by another deployment";
    deployment.relaunch(PREVIOUS, Err(refusal));
    deployment.run();

    let status = deployment.status();
    assert_eq!(status["phase"], "rolled_back");
    let unserved = status["unserved"]
        .as_array()
        .expect("the status names the replicas left unserved");
    assert_eq!(unserved.len(), 1, "{unserved:?}");
    let entry = unserved[0].as_str().expect("an entry states its launch");
    assert!(
        entry.contains(&format!("launch generation {PREVIOUS}")) && entry.ends_with(refusal),
        "{entry}"
    );
    // The previous epoch was never stated to serve again: no request returns to an engine that
    // did not start.
    assert_ne!(*deployment.epochs.served().borrow(), SERVING);
}

/// A rollback at the operator's decision whose previous engine does not start again leaves the
/// replica to the target that still serves it: the target is neither drained nor stopped, the
/// update still ends rolled back, the status names the replica kept on the target epoch, and the
/// target epoch stays serving, its storage never retired.
#[test]
fn a_replica_whose_previous_engine_does_not_start_again_stays_on_its_target() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();
    deployment
        .updater
        .rollback(decision("worse"))
        .expect("an update is on trial");
    deployment.run();

    let refusal = "the GPUs the epoch ran on are held by another deployment";
    for relaunch in deployment.updater.relaunches() {
        assert!(
            deployment
                .updater
                .relaunch_failed(relaunch, refusal.to_owned(), vec![SPAWNED]),
            "the target keeps serving the replica"
        );
    }
    deployment.run();

    let status = deployment.status();
    assert_eq!(status["phase"], "rolled_back");
    assert!(status.get("unserved").is_none(), "{status}");
    let kept = status["on_target"]
        .as_array()
        .expect("the status names the replicas kept on the target epoch");
    assert_eq!(kept.len(), 1, "{kept:?}");
    let entry = kept[0].as_str().expect("an entry states its launch");
    assert!(
        entry.starts_with(&format!("launch generation {PREVIOUS}: {refusal}"))
            && entry.contains(&SPAWNED.to_string()),
        "{entry}"
    );
    assert_eq!(names(&deployment.engines.received(SPAWNED)), ["promote"]);
    assert!(!deployment.stopped().contains(&Some(SPAWNED)));
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Serving);
    assert!(
        deployment
            .engines
            .claims()
            .iter()
            .all(|claim| !claim.retire.contains(&TARGET)),
        "the epoch a replica serves is retired"
    );
}

/// A rollback for a wrong value a target computed keeps no replica on a target: the replica whose
/// previous engine does not start again serves nothing, although its own target still serves,
/// and that target is drained and stopped with the target that faulted.
#[test]
fn a_rollback_for_a_wrong_value_keeps_no_replica_on_a_target() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.serve(SECOND);
    // Two replicas, each one engine: the first moves from launch PREVIOUS to SPAWNED, the second
    // from SECOND to SPAWNED_PEER.
    let nodes = vec![
        update::node(
            HOST.to_owned(),
            0,
            PREVIOUS,
            PREVIOUS,
            scopes(0..1),
            deployment.layout(),
            SERVING,
        ),
        update::node(
            HOST.to_owned(),
            1,
            SECOND,
            SECOND,
            scopes(1..2),
            deployment.layout(),
            SERVING,
        ),
    ];
    let mut switch = deployment.switch(vec![
        (target_launch(HOST, 0, SPAWNED), Vec::new()),
        (target_launch(HOST, 1, SPAWNED_PEER), Vec::new()),
    ]);
    switch.target_layouts = vec![deployment.layout(), deployment.layout()];
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));
    deployment.engines.exit(HOST, SECOND, "exit status: 0");
    deployment.run();

    // The first replica's target faults on its device: the update rolls back for a wrong value.
    let fault = deployment
        .engines
        .engine(SPAWNED)
        .fault("an illegal address");
    deployment.engines.report(SPAWNED, fault);
    deployment.run();
    assert_eq!(deployment.status()["failure"]["kind"], "device_fault");

    let refusal = "the GPUs the epoch ran on are held by another deployment";
    for relaunch in deployment.updater.relaunches() {
        assert_eq!(relaunch.launch(), SECOND);
        assert!(
            !deployment
                .updater
                .relaunch_failed(relaunch, refusal.to_owned(), vec![SPAWNED_PEER]),
            "a target serves on after a wrong value"
        );
    }
    deployment.run();

    let status = deployment.status();
    assert_eq!(status["phase"], "rolled_back");
    assert!(status.get("on_target").is_none(), "{status}");
    let unserved = status["unserved"]
        .as_array()
        .expect("the status names the replicas left unserved");
    assert_eq!(unserved.len(), 1, "{unserved:?}");
    let entry = unserved[0].as_str().expect("an entry states its launch");
    assert!(
        entry.contains(&format!("launch generation {SECOND}")) && entry.ends_with(refusal),
        "{entry}"
    );
    assert_eq!(
        names(&deployment.engines.received(SPAWNED_PEER)),
        ["promote", "drain"]
    );
    let stopped = deployment.stopped();
    assert!(
        stopped.contains(&Some(SPAWNED)) && stopped.contains(&Some(SPAWNED_PEER)),
        "{stopped:?}"
    );
    assert_eq!(deployment.record(TARGET).status, CoreEpochStatus::Released);
}

/// A relaunch stated started at the launch it replaces is no start: the replica serves nothing,
/// and the previous epoch is not stated to serve again.
#[test]
fn a_relaunch_stated_at_the_launch_it_replaces_is_no_start() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    deployment.engines.exit(HOST, PREVIOUS, "exit status: 0");
    deployment.run();
    deployment
        .updater
        .rollback(decision("worse"))
        .expect("an update is on trial");
    deployment.run();

    for relaunch in deployment.updater.relaunches() {
        deployment
            .updater
            .done(|now_ns| relaunch.started(PREVIOUS, now_ns));
    }
    deployment.run();

    let status = deployment.status();
    assert_eq!(status["phase"], "rolled_back");
    let unserved = status["unserved"]
        .as_array()
        .expect("the status names the replicas left unserved");
    assert_eq!(unserved.len(), 1, "{unserved:?}");
    assert_ne!(*deployment.epochs.served().borrow(), SERVING);
}

/// A commit whose stops of the previous epoch's engine are not proven, here because its node does
/// not end it in time, reclaims none of that epoch's storage: the commit's claim retires nothing,
/// and the status says the storage stays held.
#[test]
fn a_stop_without_proof_leaves_the_previous_epochs_storage_held() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.refuse(Refusals {
        stop: Some("host-0: the processes of launch generations [4] did not end".to_owned()),
        ..Refusals::default()
    });
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Trial)));

    assert!(deployment.updater.commit().is_some());
    deployment.run();

    assert_eq!(deployment.stopped(), vec![Some(PREVIOUS)]);
    let claims = deployment.engines.claims();
    assert!(
        claims.iter().all(|claim| !claim.retire.contains(&SERVING)),
        "a claim retires the unproven epoch: {claims:?}"
    );
    let report = deployment.updater.status().expect("the update ran");
    assert_eq!(report.phase, Stage::Committed);
    let kept = report.storage_kept;
    assert!(
        kept.iter()
            .any(|kept| kept.starts_with(&format!("epoch {SERVING}:"))),
        "{kept:?}"
    );
    assert!(
        deployment.updater.retiring().is_empty(),
        "nor does it await retirement while the engine may run"
    );
}

/// The storage a commit left held for a previous engine whose stop proved nothing is retired once
/// the engine's exit proves it ended, though no update is in flight then: the daemon notes the
/// epoch retirable, and the serving layout it is then given retires the epoch by a claim on the
/// host the epoch's engine ran on.
#[test]
fn an_unproven_engines_exit_with_no_update_in_flight_retires_its_epoch() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.refuse(Refusals {
        stop: Some("host-0: the processes of launch generations [4] did not end".to_owned()),
        ..Refusals::default()
    });
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.updater.in_flight(), None);
    assert!(deployment.updater.retiring().is_empty());
    let mut retirable = deployment.updater.watch_retirable();
    retirable.borrow_and_update();

    // The previous engine's process ends while no update is in flight.
    deployment
        .engines
        .exit(HOST, PREVIOUS, "signal: 9 (SIGKILL)");
    deployment.run();
    assert_eq!(deployment.updater.retiring(), [SERVING]);
    assert!(retirable.has_changed().expect("the updater is up"));

    // The leader states the engine that serves: the target epoch claims the host, retiring the
    // previous epoch there.
    let claimed = deployment.engines.claims().len();
    let target = update::node(
        HOST.to_owned(),
        0,
        SPAWNED,
        SPAWNED,
        scopes(0..1),
        deployment.layout(),
        TARGET,
    );
    assert!(deployment.updater.retire(vec![target]));
    deployment.run();
    let claims = deployment.engines.claims();
    let retiring = &claims[claimed..];
    assert_eq!(retiring.len(), 1, "{retiring:?}");
    assert_eq!(retiring[0].epoch, TARGET);
    assert_eq!(retiring[0].retire, [SERVING]);
    assert!(deployment.updater.retiring().is_empty());
    assert!(deployment.updater.is_quiescent());
}

/// A change waits for a committed update still in flight, awaiting the ends of the effects that
/// release what it kept, to end, and is refused while an update that has not committed is in
/// flight.
#[test]
fn a_change_waits_for_a_committed_update_in_flight_to_end() {
    use futures::FutureExt as _;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert!(matches!(
        deployment.updater.committed_ended().now_or_never(),
        Some(Err(crate::updates::UpdateError::InProgress))
    ));

    deployment.updater.commit().expect("an update is on trial");
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Committed)));
    let mut waiting = Box::pin(deployment.updater.committed_ended());
    assert!((&mut waiting).now_or_never().is_none());

    deployment.engines.run(&deployment.updater, BUILD);
    assert_eq!(deployment.updater.in_flight(), None);
    assert!(matches!(waiting.now_or_never(), Some(Ok(()))));
}

/// A committed epoch update is settled, and the change that follows it converges, only once
/// the update left the updater's flight: the effects of its committed phase, which release what
/// the previous epoch kept, ended.
#[test]
fn a_committed_update_is_settled_once_it_left_the_flight() {
    use futures::FutureExt as _;

    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    let mut settled = Box::pin(deployment.updater.settled(1));
    assert!((&mut settled).now_or_never().is_none(), "settled on trial");

    deployment.updater.commit().expect("an update is on trial");
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Committed)));
    assert!(
        (&mut settled).now_or_never().is_none(),
        "settled while its committed phase is in flight"
    );

    deployment.engines.run(&deployment.updater, BUILD);
    assert_eq!(deployment.updater.in_flight(), None);
    assert_eq!(settled.now_or_never(), Some(Some(Stage::Committed)));
}

/// A change an epoch update carries renames the deployment once the update commits: the name
/// stays the serving one while the update prepares and is on trial, and an update that rolls
/// back leaves it.
#[test]
fn an_epoch_update_renames_the_deployment_once_it_commits() {
    use futures::FutureExt as _;

    let rename = |deployment: &Deployment, served: &std::sync::Mutex<Arc<str>>| {
        crate::leader::rename_at_commit(&deployment.updater, 1, served, Arc::from("renamed"))
            .now_or_never()
            .is_some()
    };
    let name = |served: &std::sync::Mutex<Arc<str>>| served.lock().unwrap().to_string();

    let mut committed = Deployment::new(Refusals::default());
    let update = committed.epoch(1, LONG);
    committed.apply(update);
    let served = std::sync::Mutex::new(Arc::from("serving"));
    assert!(!rename(&committed, &served), "the update is on trial");
    assert_eq!(name(&served), "serving");
    committed.updater.commit().expect("an update is on trial");
    committed.run();
    assert!(rename(&committed, &served), "the update committed");
    assert_eq!(name(&served), "renamed");

    let mut rolled_back = Deployment::new(Refusals::default());
    let update = rolled_back.epoch(1, LONG);
    rolled_back.apply(update);
    rolled_back
        .updater
        .rollback(decision("worse"))
        .expect("an update is on trial");
    rolled_back.run();
    let served = std::sync::Mutex::new(Arc::from("serving"));
    assert!(rename(&rolled_back, &served), "the update ended");
    assert_eq!(name(&served), "serving");
}

/// The same commit with the node's proof of the stop retires the previous epoch's storage.
#[test]
fn a_proven_stop_lets_the_commit_retire_the_previous_epoch() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert!(deployment.updater.commit().is_some());
    deployment.run();

    let timeline = deployment.engines.timeline();
    assert!(seen_at(&timeline, stopping(PREVIOUS)) < seen_at(&timeline, retiring(HOST, SERVING)));
    let report = deployment.updater.status().expect("the update ran");
    assert!(report.storage_kept.is_empty());
}

/// A commit's claim of the previous epoch on a host where only the update's own node ran, whose
/// stops ended without proof, keeps the scopes that node used: the engine may still serve on
/// them. The claim names no bystander there (the epoch's bystander runs on another host), so a
/// claim of its own scopes alone would name none and end the epoch's storage under the engine.
#[test]
fn a_commit_keeps_the_storage_an_unproven_engine_uses_where_no_bystander_runs() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment.engines.serve(SECOND);
    let nodes = deployment.nodes(1);
    let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
    switch.bystanders = vec![update::node(
        OTHER.to_owned(),
        1,
        SECOND,
        SECOND,
        scopes(1..2),
        deployment.layout(),
        SERVING,
    )];
    let update = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.engines.refuse(Refusals {
        stop: Some("host-0: the processes of launch generations [4] did not end".to_owned()),
        ..Refusals::default()
    });
    deployment.apply(update);
    assert!(deployment.updater.commit().is_some());
    deployment.run();
    assert_eq!(deployment.status()["phase"], "committed");

    let kept: Vec<_> = deployment
        .engines
        .claims()
        .into_iter()
        .filter(|claim| claim.host == HOST && claim.epoch == SERVING)
        .collect();
    assert!(
        !kept.is_empty(),
        "the previous epoch is claimed on its host"
    );
    for claim in kept {
        assert_eq!(claim.scopes, scopes(0..1), "{claim:?}");
        assert!(claim.release.is_empty(), "{claim:?}");
    }
}

/// An epoch update whose plan starts no target engine is abandoned at preparation: no engine
/// would serve its epoch, so neither a share of the new requests nor its commit could route
/// there. Nothing is routed to its epoch, the previous epoch serves on untouched, and the next
/// update starts.
#[test]
fn an_epoch_update_with_no_target_is_abandoned_at_preparation() {
    let mut deployment = Deployment::new(Refusals::default());
    let nodes = deployment.nodes(1);
    let mut switch = deployment.switch(Vec::new());
    switch.share = WHOLE / 2;
    let empty = deployment.epoch_over(1, nodes, switch, LONG);
    deployment.apply(empty);
    deployment.run();
    assert_eq!(deployment.status()["phase"], "abandoned");
    assert_eq!(deployment.updater.in_flight(), None);
    assert_ne!(*deployment.epochs.served().borrow(), TARGET);
    assert!(names(&deployment.engines.received(PREVIOUS)).is_empty());

    let update = deployment.epoch(2, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");
}

/// An epoch update whose target takes half of the new requests at first.
fn part_share(deployment: &mut Deployment) -> (UpdateConfig, ActivePayload) {
    let nodes = deployment.nodes(1);
    let mut switch = deployment.switch(vec![(target_launch(HOST, 0, SPAWNED), Vec::new())]);
    switch.share = WHOLE / 2;
    deployment.epoch_over(1, nodes, switch, LONG)
}

/// With a part share the previous epoch serves on beside the target into the trial, the target
/// taking that share of the new requests; once the operator sets the share whole the previous
/// epoch drains, and the update commits.
#[test]
fn a_part_share_keeps_the_previous_epoch_serving_until_it_is_whole() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = part_share(&mut deployment);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(*deployment.epochs.served().borrow(), TARGET);
    assert_eq!(*deployment.epochs.share().borrow(), WHOLE / 2);
    assert!(names(&deployment.engines.received(PREVIOUS)).is_empty());

    deployment.updater.steer(false, WHOLE);
    deployment.run();
    assert_eq!(*deployment.epochs.share().borrow(), WHOLE);
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["drain"]);

    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(deployment.status()["phase"], "committed");
}

/// A commit of an update whose target takes a part of the new requests makes the share whole
/// first: the previous epoch drains, and the update commits once it drained.
#[test]
fn a_commit_makes_a_part_share_whole_and_drains_the_previous_epoch_first() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = part_share(&mut deployment);
    deployment.apply(update);
    deployment.updater.commit().expect("an update is on trial");
    deployment.run();
    assert_eq!(*deployment.epochs.share().borrow(), WHOLE);
    assert_eq!(names(&deployment.engines.received(PREVIOUS)), ["drain"]);
    assert_eq!(deployment.status()["phase"], "committed");
}

/// [`Updater::wait_quiescent`] waits for an abandoned update's cleanup effects (stopping failed
/// targets and retiring their claims) rather than failing immediately with an in-progress error,
/// so rollback image re-exec (`execute_previous`) does not race with `Stage::Abandoned`, while
/// still rejecting a genuinely active update immediately.
#[tokio::test]
async fn wait_quiescent_waits_for_abandoned_update_to_clear() {
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.settle();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Preparing)));
    // An active (non-terminal) update fails immediately.
    assert!(deployment.updater.wait_quiescent().await.is_err());

    // Target exits during prepare -> enters Stage::Abandoned with cleanup effects pending until
    // `deployment.run()` drives them to completion.
    deployment.engines.exit(HOST, SPAWNED, "signal: 9");
    deployment.updater.advance();
    assert_eq!(deployment.updater.in_flight(), Some((1, Stage::Abandoned)));
    // Waiting on an abandoned update blocks for cleanup instead of failing immediately.
    let pending = tokio::time::timeout(
        Duration::from_millis(50),
        deployment.updater.wait_quiescent(),
    )
    .await;
    assert!(
        pending.is_err(),
        "wait_quiescent must wait for abandoned cleanup instead of returning {pending:?}"
    );

    deployment.run();
    deployment
        .updater
        .wait_quiescent()
        .await
        .expect("wait_quiescent succeeds once abandoned cleanup completes");
    assert_eq!(deployment.updater.in_flight(), None);
    assert!(deployment.updater.is_quiescent());
}

/// An epoch update holds every moved serving world's sanitizer via linear `HoldSanitizer` effects
/// before spawning any target engine, abandons without spawning if holding fails, and releases
/// held sanitizers on abandon and rollback (never on commit).
#[test]
fn epoch_update_holds_sanitizers_before_spawn_and_releases_on_abandon_or_rollback() {
    // 1. Holding fails -> update abandons with zero target spawns.
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    deployment.engines.settle(&deployment.updater);
    let holds = deployment.updater.hold_sanitizers();
    assert_eq!(holds.len(), 1, "one serving world head must be held");
    assert_eq!(holds[0].0.launch(), PREVIOUS);
    assert!(holds[0].0.held());
    assert!(deployment.engines.stops().is_empty());
    let (hold, _) = holds.into_iter().next().unwrap();
    deployment
        .updater
        .done(|now_ns| hold.failed("sanitizer hold failed".to_owned(), now_ns));
    deployment.engines.settle(&deployment.updater);
    assert_eq!(deployment.status()["phase"], "abandoned");
    assert!(deployment.updater.hold_sanitizers().is_empty());

    // 2. Holding succeeds, then operator rolls back while preparing -> sanitizer is released.
    let mut deployment = Deployment::new(Refusals::default());
    let update = deployment.epoch(1, LONG);
    deployment
        .updater
        .apply(update)
        .expect("no update is in flight");
    let (hold, _) = deployment
        .updater
        .hold_sanitizers()
        .into_iter()
        .next()
        .expect("hold effect emitted");
    assert!(hold.held());
    deployment.updater.done(|now_ns| hold.done(now_ns));
    deployment.engines.settle(&deployment.updater);
    deployment
        .updater
        .rollback(decision("abandon after hold"))
        .expect("update in flight");
    deployment.engines.settle(&deployment.updater);
    let releases = deployment.updater.hold_sanitizers();
    assert_eq!(
        releases.len(),
        1,
        "held sanitizer must be released on abandon"
    );
    assert_eq!(releases[0].0.launch(), PREVIOUS);
    assert!(!releases[0].0.held());
    for (release, _) in releases {
        deployment.updater.done(|now_ns| release.done(now_ns));
    }
    assert_eq!(deployment.status()["phase"], "abandoned");
}

/// An epoch update's status states the rows (real requests) its target's sanitizer
/// calibrated the bounds it admitted the target under on, and the placements its batch
/// replayed, as the target's `Parked` report states them.
#[test]
fn an_epoch_updates_status_states_the_rows_its_targets_bounds_were_calibrated_on() {
    let mut deployment = Deployment::new(Refusals::default());
    deployment
        .engines
        .arm_spawned(|engine| engine.state_calibration(Some(1), Some(4)));
    let update = deployment.epoch(1, LONG);
    deployment.apply(update);
    assert_eq!(deployment.status()["phase"], "trial");
    assert_eq!(deployment.status()["calibration_rows"], 1);
    assert_eq!(deployment.status()["calibration_placements"], 4);
}
