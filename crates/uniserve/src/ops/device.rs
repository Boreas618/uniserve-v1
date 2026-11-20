//! Launch argument representation and ABI entry encoding shared by operators and kernel launches.

use crate::Result;
use crate::tensor::Tensor;

/// An argument of a launch. A tensor the kernel writes is passed by `&mut`, so the base knows
/// what every launch wrote.
#[derive(Debug)]
pub enum Arg<'a> {
    Read(&'a Tensor),
    Write(&'a mut Tensor),
    Float(f32),
    Integer(usize),
    /// A tensor the kernel makes, of the shape and element type it chooses: the base binds the
    /// [`Tensor::unbound`] it is passed.
    Output(&'a mut Tensor),
    /// A name the kernel reads, such as the function a range marker belongs to.
    Text(&'a str),
}

impl<'a> From<&'a Tensor> for Arg<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        Self::Read(tensor)
    }
}

impl<'a> From<&'a mut Tensor> for Arg<'a> {
    fn from(tensor: &'a mut Tensor) -> Self {
        Self::Write(tensor)
    }
}

impl From<f32> for Arg<'_> {
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

/// An argument read back as the field of an operator's arguments it was listed from
/// ([`crate::ops::Op::from_arguments`]): each fails for an argument of another kind.
impl<'a> Arg<'a> {
    /// The tensor a [`Arg::Read`] names.
    pub fn read(self) -> Result<&'a Tensor> {
        match self {
            Self::Read(tensor) => Ok(tensor),
            other => Err(listed("a tensor read", &other)),
        }
    }

    /// The tensor a [`Arg::Write`] names.
    pub fn write(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Write(tensor) => Ok(tensor),
            other => Err(listed("a tensor written", &other)),
        }
    }

    /// The unbound tensor an [`Arg::Output`] names.
    pub fn output(self) -> Result<&'a mut Tensor> {
        match self {
            Self::Output(tensor) => Ok(tensor),
            other => Err(listed("a tensor made", &other)),
        }
    }

    /// The value of an [`Arg::Float`].
    pub fn float(self) -> Result<f32> {
        match self {
            Self::Float(value) => Ok(value),
            other => Err(listed("a float", &other)),
        }
    }

    /// The value of an [`Arg::Integer`].
    pub fn integer(self) -> Result<usize> {
        match self {
            Self::Integer(value) => Ok(value),
            other => Err(listed("an integer", &other)),
        }
    }

    /// The text of an [`Arg::Text`].
    pub fn text(self) -> Result<&'a str> {
        match self {
            Self::Text(text) => Ok(text),
            other => Err(listed("a text", &other)),
        }
    }
}

/// The failure of reading `argument` as `expected`.
fn listed(expected: &str, argument: &Arg<'_>) -> crate::Error {
    crate::Error::new(format!(
        "an operator's argument list holds {argument:?} where its arguments take {expected}"
    ))
}

impl From<usize> for Arg<'_> {
    fn from(value: usize) -> Self {
        Self::Integer(value)
    }
}

/// The arguments of a launch, in the kernel's parameter order.
#[macro_export]
macro_rules! args {
    ($($argument:expr),* $(,)?) => {
        &mut [$($crate::compute::Arg::from($argument)),*]
    };
}

/// The entries of an argument list, as the imports `call` and `launch` read them
/// ([`crate::abi::ArgEntry`]), and their count.
pub(crate) fn entries(arguments: &mut [Arg<'_>]) -> (Vec<u8>, usize) {
    use crate::abi::ArgKind;
    #[cfg(target_arch = "wasm32")]
    use crate::abi::pack;

    let mut bytes = Vec::with_capacity(arguments.len() * crate::abi::ARG_ENTRY);
    for argument in arguments.iter_mut() {
        let (kind, value) = match argument {
            Arg::Read(tensor) => (ArgKind::Read, u64::from(tensor.id)),
            Arg::Write(tensor) => (ArgKind::Write, u64::from(tensor.id)),
            Arg::Float(value) => (ArgKind::Float, u64::from(value.to_bits())),
            Arg::Integer(value) => (ArgKind::Integer, *value as u64),
            // The base writes the new tensor's handle into the tensor's one field.
            Arg::Output(tensor) => (ArgKind::Output, (&raw mut tensor.id) as usize as u64),
            // A module's text is its pointer and length in its 32-bit memory, packed into the
            // entry's word; a built-in package's pointer takes the whole word, and its length
            // the entry's second field.
            #[cfg(target_arch = "wasm32")]
            Arg::Text(text) => (
                ArgKind::Text,
                pack(text.as_ptr() as usize as u32, text.len() as u32),
            ),
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => (ArgKind::Text, text.as_ptr() as usize as u64),
        };
        let second: u32 = match argument {
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => text.len() as u32,
            _ => 0,
        };
        bytes.extend_from_slice(&(kind as u32).to_le_bytes());
        bytes.extend_from_slice(&second.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    (bytes, arguments.len())
}
