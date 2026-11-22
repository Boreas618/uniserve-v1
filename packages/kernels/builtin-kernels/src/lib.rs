//! Built-in numerical kernels, safetensors weight loader (`load/safetensors`), and host storage
//! tier (`Tier: host`) compiled into `evoserve-builtins`.

mod attention;
mod core;
mod functional;
mod indexed;
mod load;
mod media;
mod moe;
mod pixels;
mod primitives;
mod progress;
mod quantized;
mod quantized_moe;
mod recurrent;
mod rows;
mod sampling;
mod speculative;
mod tensor;
mod triton;

/// Registers every built-in kernel and the built-in `"host"` storage tier.
pub fn register() {
    load::register();
    primitives::register();
    sampling::register();
    progress::register();
    rows::register();
    media::register();
    pixels::register();
    core::register();
    quantized::register();
    quantized_moe::register();
    tensor::register();
    moe::register();
    recurrent::register();
    attention::register();
    indexed::register();
    functional::register();
    speculative::register();
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;

    #[test]
    fn helpers_parse_extents_ranges_and_stitch_tables() {
        assert_eq!(
            crate::triton::parse_extents("1,2,2;0,0,0;1,1,1").unwrap(),
            vec![1, 2, 2, 0, 0, 0, 1, 1, 1]
        );
        assert_eq!(
            crate::triton::parse_ranges("0..4,2..6").unwrap(),
            vec![(0, 4), (2, 6)]
        );
        assert_eq!(
            crate::functional::axis_stitch_table(&[(0, 4), (2, 6)], 6),
            vec![
                0, 0, 0, // pos 0 -> tile 0, local 0, seam 0
                0, 1, 0, // pos 1 -> tile 0, local 1, seam 0
                1, 0, 2, // pos 2 -> tile 1, local 0, seam 2
                1, 1, 2, // pos 3 -> tile 1, local 1, seam 2
                1, 2, 0, // pos 4 -> tile 1, local 2, seam 0
                1, 3, 0, // pos 5 -> tile 1, local 3, seam 0
            ]
        );
    }

    #[test]
    fn add_rms_norm_updates_residual_in_place_without_temp_or_copy() {
        use std::sync::{Arc, Mutex};

        use layers::ops::AddRmsNormArgs;
        use evoserve::abi::{self, Argument};
        use evoserve::base::test_objects::{self, Dispatcher};
        use evoserve::interface::{Interface, output};
        use evoserve::kernel::Kernel;
        use evoserve::objects::{DeviceObject, ModuleObject, TensorObject};
        use evoserve::tensor::{DType, Tensor};
        use evoserve::{Error, Result};

        #[derive(Default)]
        struct Log {
            temp_allocs: usize,
            copies: usize,
            launches: Vec<([u64; 3], Vec<Argument>)>,
        }

        struct Mock {
            next_handle: u32,
            shapes: BTreeMap<u32, (Vec<u64>, DType)>,
            log: Arc<Mutex<Log>>,
        }

        impl Dispatcher for Mock {
            fn call(
                &mut self,
                handle: u32,
                interface: &str,
                method: u32,
                input: &[u8],
            ) -> Result<Vec<u8>> {
                let idx = method as usize;
                match interface {
                    "Tensor" => match <dyn TensorObject as Interface>::METHODS.get(idx).copied() {
                        Some("shape") => output(&self.shapes[&handle].0),
                        Some("dtype") => output(&abi::dtype_code(self.shapes[&handle].1)),
                        Some("copy_from") => {
                            self.log.lock().unwrap().copies += 1;
                            output(&())
                        }
                        Some("release") => output(&()),
                        other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                    },
                    "Device" => match <dyn DeviceObject as Interface>::METHODS.get(idx).copied() {
                        Some("tensor_new") => {
                            let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                            let dtype = abi::dtype_of(dtype_code)
                                .ok_or_else(|| Error::new("invalid dtype code"))?;
                            let id = self.next_handle;
                            self.next_handle += 1;
                            self.shapes.insert(id, (shape, dtype));
                            output(&id)
                        }
                        Some("tensor_temporary") => {
                            self.log.lock().unwrap().temp_allocs += 1;
                            output(&99_u32)
                        }
                        Some("compile_module") => output(&100_u32),
                        other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                    },
                    "Module" => match <dyn ModuleObject as Interface>::METHODS.get(idx).copied() {
                        Some("launch") => {
                            let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                            self.log.lock().unwrap().launches.push((grid, args));
                            output(&())
                        }
                        other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                    },
                    other => Err(Error::new(format!("unexpected interface {other}"))),
                }
            }

            fn startup(&mut self, interface: &str) -> Result<u32> {
                // The device is the one service the kernels reach; tensors are numbered from 1.
                match interface {
                    "Device" => Ok(u32::MAX),
                    other => Err(Error::new(format!("unexpected service {other}"))),
                }
            }
        }

        let log = Arc::new(Mutex::new(Log::default()));
        let mock = Mock {
            next_handle: 1,
            shapes: BTreeMap::new(),
            log: Arc::clone(&log),
        };

        let (_, res) = test_objects::scope(Box::new(mock), || {
            let x = Tensor::new(&[4, 128], DType::Bf16);
            let mut residual = Tensor::new(&[4, 128], DType::Bf16);
            let weight = Tensor::new(&[128], DType::Bf16);
            let mut out = Tensor::new(&[4, 128], DType::Bf16);
            crate::core::BuiltinAddRmsNorm.launch(AddRmsNormArgs {
                x: &x,
                residual: &mut residual,
                weight: &weight,
                eps: 1e-6,
                centred: false,
                out: &mut out,
            })
        });
        res.unwrap();

        let recorded = log.lock().unwrap();
        assert_eq!(recorded.temp_allocs, 0, "must not allocate temp residual");
        assert_eq!(recorded.copies, 0, "must not issue CopyStrided back-copy");
        assert_eq!(recorded.launches.len(), 1);
        assert_eq!(recorded.launches[0].0, [4, 1, 1]);
        assert_eq!(
            recorded.launches[0].1,
            vec![
                Argument::Read(1),
                Argument::Write(2),
                Argument::Read(3),
                Argument::Write(4),
                Argument::Integer(128),
                Argument::Float(f64::from(1e-6_f32)),
            ]
        );
    }
}
