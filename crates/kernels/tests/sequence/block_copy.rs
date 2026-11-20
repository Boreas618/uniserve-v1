//! The block copy's kernels on the device: a snapshot of the blocks an index vector names out of
//! a strided block-major field, and its scatter into the blocks another vector names, against
//! the rows and blocks they name, bit for bit. A negative index reads and writes nothing.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::block_copy::{CacheBlockScatter, CacheBlockSnapshot, ScatterArgs, SnapshotArgs};

#[test]
fn a_snapshot_and_its_scatter_move_whole_blocks() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (dtype, inner) in [(DType::BF16, 16), (DType::U8, 40)] {
        let (blocks, rows) = (6, 3);
        // A field whose rows are a window of wider storage: block-major, strided.
        let storage: Vec<f32> = (0..blocks * rows * 2 * inner)
            .map(|index| (index % 251) as f32)
            .collect();
        let storage = Tensor::from_vec(storage, (blocks, rows, 2 * inner), &nn::Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let field = storage.narrow(2, inner, inner).unwrap();
        let width = rows * inner;

        let taken = [4_i64, 1, -1];
        let expected_snapshot: Vec<Tensor> = taken
            .iter()
            .map(|&block| {
                if block < 0 {
                    Tensor::zeros((1, width), dtype, &nn::Device::Cpu).unwrap()
                } else {
                    field
                        .narrow(0, block as usize, 1)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                        .reshape((1, width))
                        .unwrap()
                }
            })
            .collect();
        let expected_snapshot = Tensor::cat(&expected_snapshot, 0).unwrap();

        // The snapshot's rows go to blocks 0, 5 and nowhere.
        let targets = [0_i64, 5, -1];
        let mut expected_field = field.contiguous().unwrap();
        for (row, &block) in targets.iter().enumerate() {
            if block >= 0 {
                let moved = expected_snapshot
                    .narrow(0, row, 1)
                    .unwrap()
                    .reshape((1, rows, inner))
                    .unwrap();
                expected_field = expected_field
                    .slice_assign(
                        &[block as usize..block as usize + 1, 0..rows, 0..inner],
                        &moved,
                    )
                    .unwrap();
            }
        }

        let storage = bench.upload(&storage);
        let field = storage.narrow(2, inner, inner).unwrap();
        let taken = bench.upload(&Tensor::from_vec(taken.to_vec(), 3, &nn::Device::Cpu).unwrap());
        let targets =
            bench.upload(&Tensor::from_vec(targets.to_vec(), 3, &nn::Device::Cpu).unwrap());
        let snapshot = bench.upload(&Tensor::zeros((3, width), dtype, &nn::Device::Cpu).unwrap());
        bench.run(|| {
            Ok(ops::call::<CacheBlockSnapshot>(SnapshotArgs {
                field: ops::operand(&field)?,
                blocks: ops::operand(&taken)?,
                snapshot: ops::operand(&snapshot)?,
            })?)
        });
        let snapshotted = bench.download(&snapshot);
        assert_eq!(
            support::max_difference(&snapshotted, &expected_snapshot),
            0.0,
            "{dtype:?} snapshot"
        );

        bench.run(|| {
            Ok(ops::call::<CacheBlockScatter>(ScatterArgs {
                field: ops::operand(&field)?,
                blocks: ops::operand(&targets)?,
                snapshot: ops::operand(&snapshot)?,
            })?)
        });
        let scattered = bench
            .download(&storage)
            .narrow(2, inner, inner)
            .unwrap()
            .contiguous()
            .unwrap();
        assert_eq!(
            support::max_difference(&scattered, &expected_field),
            0.0,
            "{dtype:?} scatter"
        );
    }
}
