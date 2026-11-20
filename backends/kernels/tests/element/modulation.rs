//! The modulation kernels on the device: the indexed RMS modulation, with and without its gated
//! update, against the CPU's computation of the same functions, and the gated residual against
//! its two roundings written out.
//!
//! Every intermediate rounds to BF16 in the order of the eager expression on both backends; only
//! the mean square's FP32 sum is added in another order, so a value is held to the reference
//! within a few BF16 roundings of itself.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{D, DType, Device, Tensor};
use ops::modulation::{self, GatedResidual, GatedResidualArgs, ModulatedRmsNorm};

fn rounded(x: &Tensor, dtype: DType) -> nn::Result<Tensor> {
    Ok(x.to_dtype(dtype)?.to_dtype(DType::F32)?)
}

fn parameter_rows(table: &Tensor, rows: &Tensor) -> nn::Result<Tensor> {
    Ok(table
        .contiguous()?
        .index_select(rows, 0)?
        .to_dtype(DType::F32)?)
}

fn modulate_cpu(
    value: &Tensor,
    weight: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    rows: &Tensor,
    eps: f32,
    activation: DType,
) -> nn::Result<Tensor> {
    let rms = (value.sqr()?.mean_keepdim(D::Minus1)? + f64::from(eps))?
        .sqrt()?
        .recip()?;
    let weighted = value
        .broadcast_mul(&rms)?
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?;
    let normalized = rounded(&weighted, activation)?;
    let factor = rounded(&(parameter_rows(scale, rows)? + 1.0)?, activation)?;
    let scaled = rounded(&(normalized * factor)?, activation)?;
    rounded(&(scaled + parameter_rows(shift, rows)?)?, activation)
}

fn modulated_rms_norm(
    x: &Tensor,
    weight: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    rows: &Tensor,
    eps: f32,
    output: DType,
) -> nn::Result<Tensor> {
    if matches!(x.device(), Device::Cpu) {
        return Ok(modulate_cpu(
            &x.to_dtype(DType::F32)?,
            weight,
            shift,
            scale,
            rows,
            eps,
            x.dtype(),
        )?
        .to_dtype(output)?);
    }
    let value = x.contiguous()?;
    let out = ops::empty(x.shape(), output)?;
    ops::call::<ModulatedRmsNorm>(modulation::Args {
        value: ops::operand(&value)?,
        update: None,
        gate: None,
        weight: ops::operand(weight)?,
        shift: ops::operand(shift)?,
        scale: ops::operand(scale)?,
        row_indices: ops::operand(rows)?,
        out: ops::operand(&out)?,
        output_scale: None,
        retain: None,
        epsilon: eps,
    })?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn modulated_rms_norm_(
    update: Tensor,
    hidden: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    rows: &Tensor,
    eps: f32,
    output: DType,
) -> nn::Result<(Tensor, Tensor)> {
    if matches!(update.device(), Device::Cpu) {
        let activation = update.dtype();
        let gated = rounded(
            &(parameter_rows(gate, rows)? * update.to_dtype(DType::F32)?)?,
            activation,
        )?;
        let sum = rounded(&(hidden.to_dtype(DType::F32)? + gated)?, activation)?;
        let modulated = modulate_cpu(&sum, weight, shift, scale, rows, eps, activation)?;
        update.slice_set(&sum.to_dtype(activation)?, 0, 0)?;
        return Ok((modulated.to_dtype(output)?, sum.to_dtype(output)?));
    }
    let value = hidden.contiguous()?;
    let out = ops::empty(update.shape(), output)?;
    let sum = ops::empty(update.shape(), output)?;
    ops::call::<ModulatedRmsNorm>(modulation::Args {
        value: ops::operand(&value)?,
        update: Some(ops::operand(&update)?),
        gate: Some(ops::operand(gate)?),
        weight: ops::operand(weight)?,
        shift: ops::operand(shift)?,
        scale: ops::operand(scale)?,
        row_indices: ops::operand(rows)?,
        out: ops::operand(&out)?,
        output_scale: None,
        retain: Some(ops::operand(&sum)?),
        epsilon: eps,
    })?;
    Ok((out, sum))
}

/// `rows × columns` values of a fixed pattern, as `dtype` on the CPU.
fn values(rows: usize, columns: usize, phase: f32, dtype: DType) -> Tensor {
    let data: Vec<f32> = (0..rows * columns)
        .map(|index| (index as f32 * 0.37 + phase).sin() * 1.5)
        .collect();
    Tensor::from_vec(data, (rows, columns), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// Whether every element of `got` is within `roundings` BF16 roundings of `expected`'s.
fn within(got: &Tensor, expected: &Tensor, roundings: f32) -> bool {
    let read = |tensor: &Tensor| {
        let tensor = tensor.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        tensor.to_vec1::<f32>().unwrap()
    };
    let unit = 2.0_f32.powi(-8);
    let worst = read(got)
        .iter()
        .zip(read(expected))
        .map(|(got, expected)| (got - expected).abs() / (unit * expected.abs().max(1.0)))
        .fold(0.0_f32, f32::max);
    worst <= roundings
}

#[test]
fn the_modulated_norm_matches_the_cpu_with_and_without_its_update() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Rows wide enough for eight warps, and rows narrower than a power of two; the shift, scale
    // and gate tables are column windows of one table of three parameter rows.
    for (rows, width) in [(5, 3000), (4, 64)] {
        let x = values(rows, width, 0.0, DType::BF16);
        let weight = values(1, width, 1.0, DType::BF16).flatten_all().unwrap();
        let table = values(3, 3 * width, 2.0, DType::BF16);
        let parameters: Vec<u32> = (0..rows as u32).map(|row| row % 3).collect();
        let indices = Tensor::from_slice(&parameters, rows, &Device::Cpu).unwrap();
        let hidden = values(rows, width, 3.0, DType::BF16);
        let update = values(rows, width, 4.0, DType::BF16);

        let compute = |[x, weight, table, indices, hidden, update]: &[Tensor; 6]| {
            let window = |index: usize| table.narrow(1, index * width, width);
            let plain = modulated_rms_norm(
                x,
                weight,
                &window(0)?,
                &window(1)?,
                indices,
                1e-6,
                DType::BF16,
            )?;
            let (updated, sum) = modulated_rms_norm_(
                update.clone(),
                hidden,
                &window(2)?,
                weight,
                &window(0)?,
                &window(1)?,
                indices,
                1e-6,
                DType::BF16,
            )?;
            Ok([plain, updated, sum])
        };
        // The update is written in place, so the device's copy is taken before the CPU's sum
        // overwrites it.
        let inputs = [x, weight, table, indices, hidden, update];
        let device = inputs.each_ref().map(|input| bench.upload(input));
        let expected = compute(&inputs).unwrap();
        let got = bench.run(|| compute(&device));

        for (index, name) in ["the plain modulation", "the updated modulation", "the sum"]
            .into_iter()
            .enumerate()
        {
            let got = bench.download(&got[index]);
            assert!(
                within(&got, &expected[index], 8.0),
                "{name} of {rows}x{width}"
            );
        }
    }
}

#[test]
fn the_gated_residual_rounds_the_product_then_the_sum() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // More elements than one block traverses, each row selecting its gate row.
    let (rows, width) = (6, 1500);
    let hidden = values(rows, width, 0.0, DType::BF16);
    let update = values(rows, width, 1.0, DType::BF16);
    let gate = values(2, width, 2.0, DType::BF16);
    let parameters: Vec<u32> = (0..rows as u32).map(|row| row % 2).collect();
    let indices = Tensor::from_slice(&parameters, rows, &Device::Cpu).unwrap();

    let gates = gate.index_select(&indices, 0).unwrap();
    let product = (gates.to_dtype(DType::F32).unwrap() * update.to_dtype(DType::F32).unwrap())
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let expected = (hidden.to_dtype(DType::F32).unwrap() + product.to_dtype(DType::F32).unwrap())
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();

    let [hidden, update, gate, indices] =
        [hidden, update, gate, indices].map(|tensor| bench.upload(&tensor));
    bench.run(|| {
        ops::call::<GatedResidual>(GatedResidualArgs {
            hidden: ops::operand(&hidden)?,
            update: ops::operand(&update)?,
            gate: ops::operand(&gate)?,
            row_indices: ops::operand(&indices)?,
        })?;
        Ok(())
    });
    assert_eq!(
        support::max_difference(&bench.download(&update), &expected),
        0.0
    );
}
