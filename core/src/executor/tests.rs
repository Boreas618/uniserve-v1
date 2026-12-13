use super::*;

#[test]
fn a_rank_reports_ended_only_below_its_earliest_open_job() {
    let mut rank = Rank::new();
    assert!(rank.launch(1));
    assert!(rank.launch(2));
    assert!(rank.launch(3));

    // Job 2 ends first (job 1 takes several turns): nothing below job 1 is newly ended.
    assert_eq!(rank.end(2), Some(0));
    assert_eq!(rank.end(3), Some(0));
    // Once job 1 ends, every job the rank launched has ended.
    assert_eq!(rank.end(1), Some(3));
    assert_eq!(rank.ended(), 3);
}

#[test]
fn a_rank_refuses_a_launch_not_above_its_last_and_the_end_of_a_job_it_did_not_count() {
    let mut rank = Rank::new();
    assert!(rank.launch(2));
    assert!(!rank.launch(2));
    assert!(!rank.launch(1));
    assert_eq!(rank.launched(), 2);

    assert_eq!(rank.end(1), None);
    assert_eq!(rank.ended(), 0);
    assert_eq!(rank.end(2), Some(2));
    assert_eq!(rank.end(2), None);
}

#[test]
fn the_word_rises_to_the_smallest_reported_number_and_never_falls() {
    let mut word = Watermark::new(3);
    assert_eq!(word.report(0, 5), (true, None));
    assert_eq!(word.report(1, 4), (true, None));
    assert_eq!(word.report(2, 6), (true, Some(4)));
    // A late, smaller report changes nothing.
    assert_eq!(word.report(1, 2), (false, None));
    assert_eq!(word.word(), 4);
    assert_eq!(word.report(1, 7), (true, Some(5)));
    // A reporter the word does not count changes nothing.
    assert_eq!(word.report(3, 9), (false, None));
    assert_eq!(word.word(), 5);
}

#[test]
#[should_panic(expected = "at least one reporter")]
fn a_word_rejects_zero_reporters() {
    let _ = Watermark::new(0);
}

#[test]
fn numbers_rise_in_the_order_handed_and_follow_another_process() {
    let mut sequencer = Sequencer::new();
    assert_eq!(sequencer.hand(), Some(1));
    assert_eq!(sequencer.hand(), Some(2));
    sequencer.follow(7);
    sequencer.follow(3);
    assert_eq!(sequencer.last(), 7);
    assert_eq!(sequencer.hand(), Some(8));
}

#[test]
fn a_release_takes_the_largest_stamp_over_its_ranks() {
    assert_eq!(merge(3, 5), 5);
    assert_eq!(merge(5, 3), 5);
    assert_eq!(merge(0, 0), 0);
}
