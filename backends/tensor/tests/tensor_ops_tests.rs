#![cfg(test)]

#[macro_use]
mod common;

use tensor::{CpuStorage, D, DType, Device, IndexOp, Result, Storage, Tensor};

fn cmp(device: &Device) -> Result<()> {
    let t1 = Tensor::new(&[[0f32, 1f32], [2f32, 3f32], [4f32, 5f32]], device)?;
    let t2 = Tensor::new(&[[1f32, 0f32], [3f32, 3f32], [4f32, 7f32]], device)?;
    assert_eq!(t1.eq(&t2)?.to_vec2::<u8>()?, &[[0, 0], [0, 1], [1, 0]]);
    assert_eq!(t1.ne(&t2)?.to_vec2::<u8>()?, &[[1, 1], [1, 0], [0, 1]]);
    assert_eq!(t1.le(&t2)?.to_vec2::<u8>()?, &[[1, 0], [1, 1], [1, 1]]);
    assert_eq!(t1.lt(&t2)?.to_vec2::<u8>()?, &[[1, 0], [1, 0], [0, 1]]);
    assert_eq!(t1.gt(&t2)?.to_vec2::<u8>()?, &[[0, 1], [0, 0], [0, 0]]);
    assert_eq!(t1.ge(&t2)?.to_vec2::<u8>()?, &[[0, 1], [0, 1], [1, 0]]);
    Ok(())
}

fn index_select(device: &Device) -> Result<()> {
    let ids = Tensor::new(&[0u32, 2u32, 1u32], device)?;
    let t = Tensor::arange(0f32, 12f32, device)?.reshape((4, 3))?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    for dtype in [DType::U8, DType::U32, DType::I64] {
        let ids = ids.to_dtype(dtype)?;
        let hs = t.index_select(&ids, 1)?;
        assert_eq!(
            hs.to_vec2::<f32>()?,
            &[
                [0.0, 2.0, 1.0],
                [3.0, 5.0, 4.0],
                [6.0, 8.0, 7.0],
                [9.0, 11.0, 10.0]
            ]
        );
        let hs = t.index_select(&ids, 0)?;
        assert_eq!(
            hs.to_vec2::<f32>()?,
            &[[0.0, 1.0, 2.0], [6.0, 7.0, 8.0], [3.0, 4.0, 5.0]]
        );
        // Every row of the result is the selected one, through the last
        // (https://github.com/huggingface/candle/pull/1022).
        let ids = Tensor::new(&[0u32, 2u32, 1u32, 0u32, 2u32, 1u32], device)?;
        let hs = t.index_select(&ids, 0)?;
        assert_eq!(
            hs.to_vec2::<f32>()?,
            &[
                [0.0, 1.0, 2.0],
                [6.0, 7.0, 8.0],
                [3.0, 4.0, 5.0],
                [0.0, 1.0, 2.0],
                [6.0, 7.0, 8.0],
                [3.0, 4.0, 5.0],
            ]
        );

        // Test when selecting dim > 0 with ids size different from elem count of
        // target dim in source/input.
        let ids = Tensor::new(&[1u32, 0u32, 1u32], device)?;
        let t = Tensor::arange(1f32, 5f32, device)?.reshape((2, 2))?;
        assert_eq!(t.to_vec2::<f32>()?, &[[1.0, 2.0], [3.0, 4.0]]);
        let hs = t.index_select(&ids, 1)?;
        assert_eq!(hs.to_vec2::<f32>()?, &[[2.0, 1.0, 2.0], [4.0, 3.0, 4.0]]);
    }

    Ok(())
}

fn index_add(device: &Device) -> Result<()> {
    let ids = Tensor::new(&[0u32, 1u32, 1u32], device)?;
    let t = Tensor::arange(0f32, 12f32, device)?.reshape((4, 3))?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    let init = Tensor::ones((4, 2), DType::F32, device)?;
    let hs = init.index_add(&ids, &t, 1)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[[1.0, 4.0], [4.0, 10.0], [7.0, 16.0], [10.0, 22.0]],
    );
    let init = Tensor::zeros((4, 2), DType::F32, device)?;
    let ids = Tensor::new(&[1u32, 0u32, 0u32], device)?;
    let hs = init.index_add(&ids, &t, 1)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[[3.0, 0.0], [9.0, 3.0], [15.0, 6.0], [21.0, 9.0]],
    );

    let init = Tensor::zeros((6, 3), DType::F32, device)?;
    let ids = Tensor::new(&[5u32, 0u32, 1u32, 0u32], device)?;
    let hs = init.index_add(&ids, &t, 0)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [12.0, 14.0, 16.0],
            [6.0, 7.0, 8.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 2.0]
        ]
    );
    Ok(())
}

fn slice_scatter(device: &Device) -> Result<()> {
    let t = Tensor::arange(0f32, 12f32, device)?.reshape((4, 3))?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    let src = Tensor::arange(100f32, 106f32, device)?.reshape((2, 3))?;
    assert_eq!(
        t.slice_scatter0(&src, 0)?.to_vec2::<f32>()?,
        &[
            [100.0, 101.0, 102.0],
            [103.0, 104.0, 105.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    assert_eq!(
        t.slice_scatter0(&src, 1)?.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [100.0, 101.0, 102.0],
            [103.0, 104.0, 105.0],
            [9.0, 10.0, 11.0]
        ]
    );
    assert_eq!(
        t.slice_scatter0(&src, 2)?.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [100.0, 101.0, 102.0],
            [103.0, 104.0, 105.0],
        ]
    );

    // The source is a view whose storage continues past it, which is what
    // `narrow` yields. Only the two rows the view describes may be written:
    // sizing the copy from the storage instead lets it run to the end of the
    // source's buffer and overwrite the rows after the scatter point.
    let big = Tensor::arange(100f32, 112f32, device)?.reshape((4, 3))?;
    let src_view = big.narrow(0, 0, 2)?;
    assert_eq!(
        t.slice_scatter0(&src_view, 1)?.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [100.0, 101.0, 102.0],
            [103.0, 104.0, 105.0],
            [9.0, 10.0, 11.0]
        ]
    );
    // Same, with the view starting partway into its storage.
    let src_view = big.narrow(0, 2, 1)?;
    assert_eq!(
        t.slice_scatter0(&src_view, 2)?.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [106.0, 107.0, 108.0],
            [9.0, 10.0, 11.0]
        ]
    );

    // Along the second dimension: a column written into each row, and the tensor scattered into
    // left as it was.
    let rows = Tensor::new(&[[0f32, 1., 2.], [3., 4., 5.]], device)?;
    let column = Tensor::new(&[[88f32], [99.]], device)?;
    assert_eq!(
        rows.slice_scatter(&column, 1, 2)?.to_vec2::<f32>()?,
        [[0., 1., 88.], [3., 4., 99.]]
    );
    assert_eq!(rows.to_vec2::<f32>()?, [[0., 1., 2.], [3., 4., 5.]]);
    Ok(())
}

fn scatter(device: &Device) -> Result<()> {
    let t = Tensor::arange(0f32, 12f32, device)?.reshape((4, 3))?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    let ids = Tensor::new(&[[0u32, 1, 2], [3, 4, 0], [3, 3, 1], [2, 0, 4]], device)?;
    let init = Tensor::ones((4, 5), DType::F32, device)?;
    let hs = init.scatter_add(&ids, &t, 1)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [1.0, 2.0, 3.0, 1.0, 1.0],
            [6.0, 1.0, 1.0, 4.0, 5.0],
            [1.0, 9.0, 1.0, 14.0, 1.0],
            [11.0, 1.0, 10.0, 1.0, 12.0]
        ]
    );

    let hs = init.scatter(&ids, &t, 1)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0, 1.0, 1.0],
            [5.0, 1.0, 1.0, 3.0, 4.0],
            [1.0, 8.0, 1.0, 7.0, 1.0],
            [10.0, 1.0, 9.0, 1.0, 11.0]
        ]
    );

    let init = Tensor::ones((6, 3), DType::F32, device)?;
    let hs = init.scatter_add(&ids, &t, 0)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [1.0, 11.0, 6.0],
            [1.0, 2.0, 9.0],
            [10.0, 1.0, 3.0],
            [10.0, 8.0, 1.0],
            [1.0, 5.0, 12.0],
            [1.0, 1.0, 1.0]
        ]
    );
    let hs = init.scatter(&ids, &t, 0)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [0.0, 10.0, 5.0],
            [1.0, 1.0, 8.0],
            [9.0, 1.0, 2.0],
            [6.0, 7.0, 1.0],
            [1.0, 4.0, 11.0],
            [1.0, 1.0, 1.0]
        ]
    );

    let hs = {
        let ids = Tensor::new(
            &[
                [0u32, u32::MAX, 2],
                [3, 4, u32::MAX],
                [3, 3, 1],
                [u32::MAX, u32::MAX, 4],
            ],
            device,
        )?;
        init.scatter(&ids, &t, 0)?
    };
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 8.0],
            [1.0, 1.0, 2.0],
            [6.0, 7.0, 1.0],
            [1.0, 4.0, 11.0],
            [1.0, 1.0, 1.0]
        ]
    );

    init.scatter_set(&ids, &t, 0)?;
    assert_eq!(
        init.to_vec2::<f32>()?,
        &[
            [0.0, 10.0, 5.0],
            [1.0, 1.0, 8.0],
            [9.0, 1.0, 2.0],
            [6.0, 7.0, 1.0],
            [1.0, 4.0, 11.0],
            [1.0, 1.0, 1.0]
        ]
    );

    let init = Tensor::zeros((2, 2), DType::U32, device)?;
    let src = init.ones_like()?;
    assert!(init.scatter_set(&init, &src, 0).is_err());
    assert!(init.scatter_add_set(&init, &src, 0).is_err());

    Ok(())
}

fn gather(device: &Device) -> Result<()> {
    let ids = Tensor::new(&[[0u32], [2u32], [1u32], [0u32]], device)?;
    let t = Tensor::arange(0f32, 12f32, device)?.reshape((4, 3))?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        &[
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0]
        ]
    );
    let hs = t.gather(&ids, 1)?;
    assert_eq!(hs.to_vec2::<f32>()?, &[[0.0], [5.0], [7.0], [9.0]]);
    let ids = Tensor::new(
        &[[0u32, 0u32], [2u32, 0u32], [1u32, 1u32], [0u32, 2u32]],
        device,
    )?;
    let hs = t.gather(&ids, 1)?;
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[[0.0, 0.0], [5.0, 3.0], [7.0, 7.0], [9.0, 11.0]]
    );
    let ids = Tensor::new(&[[0u32, 2u32, 0u32]], device)?;
    let hs = t.gather(&ids, 0)?;
    assert_eq!(hs.to_vec2::<f32>()?, &[[0.0, 7.0, 2.0]]);
    let ids = Tensor::new(&[[0u32, 2u32, 0u32], [0u32, 1u32, 1u32]], device)?;
    let hs = t.gather(&ids, 0)?;
    assert_eq!(hs.to_vec2::<f32>()?, &[[0.0, 7.0, 2.0], [0.0, 4.0, 5.0]]);

    let hs = {
        let ids = Tensor::new(
            &[
                [0u32, 0u32],
                [2u32, u32::MAX],
                [u32::MAX, 1u32],
                [0u32, 2u32],
            ],
            device,
        )?;
        t.gather(&ids, 1)?
    };
    assert_eq!(
        hs.to_vec2::<f32>()?,
        &[[0.0, 0.0], [5.0, 0.0], [0.0, 7.0], [9.0, 11.0]]
    );

    // Random data

    // Dim: 0
    let t = Tensor::new(
        &[
            [
                [108_f32, -47., 16., -56., -83., -130., 210.],
                [253., 95., 151., 228., -210., -123., -127.],
                [-9., -217., 2., -78., 163., 245., -204.],
                [-246., 79., -238., 88., -226., -184., 171.],
                [8., -48., -153., 234., -34., 166., -153.],
                [124., 0., -10., -61., -242., -15., -238.],
            ],
            [
                [12., -64., -199., 244., -240., 156., -128.],
                [173., -57., 4., -198., 233., -110., 238.],
                [95., 82., 0., 240., 53., -211., 209.],
                [-122., 167., -212., 227., -144., 61., 118.],
                [-63., -146., 200., 244., 168., -167., 116.],
                [-125., -147., 110., -253., -178., -250., -18.],
            ],
            [
                [57., 86., -50., 56., 92., 205., -78.],
                [-137., -156., -18., 248., -61., -239., 14.],
                [-248., -30., -50., -70., -251., 250., -83.],
                [-221., 67., 72., 59., -24., -154., 232.],
                [-144., -23., -74., 5., 93., 171., 205.],
                [46., -77., -38., -226., 246., 161., -17.],
            ],
            [
                [-153., -231., -236., 161., 126., 2., -22.],
                [-229., -41., 209., 164., 234., 160., 57.],
                [223., 254., -186., -162., -46., -160., -102.],
                [65., 30., 213., -253., 59., 224., -154.],
                [-82., -203., -177., 17., 31., -256., -246.],
                [176., -135., -65., 54., -56., 210., 76.],
            ],
            [
                [-10., -245., 168., 124., -14., -33., -178.],
                [25., -43., -39., 132., -89., 169., 179.],
                [187., -215., 32., -133., 87., -7., -168.],
                [-224., -215., -5., -230., -58., -162., 128.],
                [158., -137., -122., -100., -202., -83., 136.],
                [30., -185., -144., 250., 209., -40., 127.],
            ],
            [
                [-196., 108., -245., 122., 146., -228., 62.],
                [-1., -66., 160., 137., 13., -172., -21.],
                [244., 199., -164., 28., 119., -175., 198.],
                [-62., 253., -162., 195., -95., -230., -211.],
                [123., -72., -26., -107., -139., 64., 245.],
                [11., -126., -182., 108., -12., 184., -127.],
            ],
            [
                [-159., 126., 176., 161., 73., -111., -138.],
                [-187., 214., -217., -33., -223., -201., -212.],
                [-61., -120., -166., -172., -95., 53., 196.],
                [-33., 86., 134., -152., 154., -53., 74.],
                [186., -28., -154., -174., 141., -109., 217.],
                [82., 35., 252., 145., 181., 74., -87.],
            ],
        ],
        device,
    )?;

    let ids = Tensor::new(
        &[
            [
                [6_u32, 6, 4, 3, 4, 4, 6],
                [3, 3, 2, 4, 4, 4, 6],
                [3, 3, 0, 2, 4, 6, 4],
                [2, 5, 1, 2, 6, 6, 1],
                [2, 1, 6, 5, 3, 2, 3],
                [6, 1, 0, 1, 0, 2, 6],
            ],
            [
                [4, 6, 4, 3, 3, 3, 2],
                [4, 3, 2, 4, 4, 4, 6],
                [2, 3, 0, 2, 4, 6, 4],
                [6, 5, 1, 2, 6, 6, 1],
                [4, 1, 6, 5, 3, 2, 3],
                [1, 1, 0, 1, 0, 2, 6],
            ],
            [
                [3, 6, 4, 3, 3, 3, 2],
                [2, 3, 2, 4, 4, 4, 6],
                [4, 3, 0, 2, 4, 6, 4],
                [0, 5, 1, 2, 6, 6, 1],
                [6, 1, 6, 5, 3, 2, 3],
                [4, 1, 0, 1, 0, 2, 6],
            ],
            [
                [0, 6, 4, 3, 3, 3, 2],
                [5, 3, 2, 4, 4, 4, 6],
                [0, 3, 0, 2, 4, 6, 4],
                [3, 5, 1, 2, 6, 6, 1],
                [0, 1, 6, 5, 3, 2, 3],
                [3, 1, 0, 1, 0, 2, 6],
            ],
        ],
        device,
    )?;

    let hs = t.gather(&ids, 0)?;
    assert_eq!(
        hs.to_vec3::<f32>()?,
        &[
            [
                [-159_f32, 126., 168., 161., -14., -33., -138.],
                [-229., -41., -18., 132., -89., 169., -212.],
                [223., 254., 2., -70., 87., 53., -168.],
                [-221., 253., -212., 59., 154., -53., 118.],
                [-144., -146., -154., -107., 31., 171., -246.],
                [82., -147., -10., -253., -242., 161., -87.]
            ],
            [
                [-10., 126., 168., 161., 126., 2., -78.],
                [25., -41., -18., 132., -89., 169., -212.],
                [-248., 254., 2., -70., 87., 53., -168.],
                [-33., 253., -212., 59., 154., -53., 118.],
                [158., -146., -154., -107., 31., 171., -246.],
                [-125., -147., -10., -253., -242., 161., -87.]
            ],
            [
                [-153., 126., 168., 161., 126., 2., -78.],
                [-137., -41., -18., 132., -89., 169., -212.],
                [187., 254., 2., -70., 87., 53., -168.],
                [-246., 253., -212., 59., 154., -53., 118.],
                [186., -146., -154., -107., 31., 171., -246.],
                [30., -147., -10., -253., -242., 161., -87.]
            ],
            [
                [108., 126., 168., 161., 126., 2., -78.],
                [-1., -41., -18., 132., -89., 169., -212.],
                [-9., 254., 2., -70., 87., 53., -168.],
                [65., 253., -212., 59., 154., -53., 118.],
                [8., -146., -154., -107., 31., 171., -246.],
                [176., -147., -10., -253., -242., 161., -87.]
            ]
        ]
    );

    // Dim: 1
    let t = Tensor::new(
        &[
            [
                [-117_f32, -175., 69., -163.],
                [200., 242., -21., -67.],
                [179., 150., -126., -75.],
                [-118., 38., -138., -13.],
                [-221., 136., -185., 180.],
                [58., 182., -204., -149.],
            ],
            [
                [3., -148., -58., -154.],
                [-43., 45., -108., 4.],
                [-69., -249., -71., -21.],
                [80., 110., -152., -235.],
                [-88., 7., 92., -250.],
                [-186., 207., -242., 98.],
            ],
            [
                [238., 19., 64., -242.],
                [-150., -97., 218., 58.],
                [111., -233., 204., -212.],
                [-242., -232., 83., 42.],
                [153., 62., -251., 219.],
                [-117., 36., -119., 10.],
            ],
            [
                [215., 159., -169., -27.],
                [-83., 101., -88., 169.],
                [-205., 93., 225., -64.],
                [-162., 240., 214., 23.],
                [-112., 6., 21., 245.],
                [-38., 113., 93., 215.],
            ],
            [
                [91., -188., -148., 101.],
                [74., 203., -35., 55.],
                [-116., -130., -153., -96.],
                [58., 22., -45., -194.],
                [-221., -134., 73., 159.],
                [-203., -254., 31., 235.],
            ],
            [
                [105., -53., 61., 186.],
                [-195., 234., 75., -1.],
                [51., 139., 160., -108.],
                [-173., -167., 161., 19.],
                [83., -246., 156., -222.],
                [109., 39., -149., 137.],
            ],
        ],
        device,
    )?;

    let ids = Tensor::new(
        &[
            [[4_u32, 4, 4, 2]],
            [[0, 4, 4, 3]],
            [[1, 5, 3, 4]],
            [[0, 3, 3, 2]],
            [[1, 1, 5, 2]],
            [[1, 4, 5, 4]],
        ],
        device,
    )?;

    let hs = t.gather(&ids, 1)?;
    assert_eq!(
        hs.to_vec3::<f32>()?,
        &[
            [[-221., 136., -185., -75.]],
            [[3., 7., 92., -235.]],
            [[-150., 36., 83., 219.]],
            [[215., 240., 214., -64.]],
            [[74., 203., 31., -96.]],
            [[-195., -246., -149., -222.]]
        ]
    );

    // Dim: 2
    let t = Tensor::new(
        &[
            [[-162_f32, 202.], [-126., -39.], [35., -65.], [1., 80.]],
            [[37., 248.], [-191., 89.], [117., -40.], [-217., 220.]],
        ],
        device,
    )?;

    let ids = Tensor::new(&[[[1_u32], [0], [1], [1]], [[0], [1], [0], [1]]], device)?;

    let hs = t.gather(&ids, 2)?;
    assert_eq!(
        hs.to_vec3::<f32>()?,
        &[
            [[202.], [-126.], [-65.], [80.]],
            [[37.], [89.], [117.], [220.]]
        ]
    );

    let t = Tensor::new(
        &[
            [[-21_f32, -197.], [194., 122.]],
            [[255., -106.], [-191., 250.]],
            [[33., -117.], [43., 10.]],
            [[-130., 238.], [-217., -92.]],
        ],
        device,
    )?;

    let ids = Tensor::new(
        &[
            [[0_u32, 1], [1, 0]],
            [[1, 0], [0, 1]],
            [[0, 1], [0, 1]],
            [[1, 0], [1, 0]],
        ],
        device,
    )?;

    let hs = t.gather(&ids, 2)?;
    assert_eq!(
        hs.to_vec3::<f32>()?,
        &[
            [[-21., -197.], [122., 194.]],
            [[-106., 255.], [-191., 250.]],
            [[33., -117.], [43., 10.]],
            [[238., -130.], [-92., -217.]]
        ]
    );

    Ok(())
}

fn broadcasting(device: &Device) -> Result<()> {
    let t1 = Tensor::arange(0f32, 24f32, device)?.reshape((4, 2, 3))?;
    let t2 = Tensor::new(&[100f32, 200f32], device)?;
    let s = t1.broadcast_add(&t2.reshape((2, 1))?)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[100.0, 101.0, 102.0], [203.0, 204.0, 205.0]],
            [[106.0, 107.0, 108.0], [209.0, 210.0, 211.0]],
            [[112.0, 113.0, 114.0], [215.0, 216.0, 217.0]],
            [[118.0, 119.0, 120.0], [221.0, 222.0, 223.0]]
        ]
    );
    let s = t1.t()?.broadcast_add(&t2)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[100.0, 203.0], [101.0, 204.0], [102.0, 205.0]],
            [[106.0, 209.0], [107.0, 210.0], [108.0, 211.0]],
            [[112.0, 215.0], [113.0, 216.0], [114.0, 217.0]],
            [[118.0, 221.0], [119.0, 222.0], [120.0, 223.0]]
        ]
    );
    let s = t1.broadcast_sub(&t2.reshape((2, 1))?)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[-100.0, -99.0, -98.0], [-197.0, -196.0, -195.0]],
            [[-94.0, -93.0, -92.0], [-191.0, -190.0, -189.0]],
            [[-88.0, -87.0, -86.0], [-185.0, -184.0, -183.0]],
            [[-82.0, -81.0, -80.0], [-179.0, -178.0, -177.0]]
        ]
    );
    let s = t1.t()?.broadcast_sub(&t2)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[-100.0, -197.0], [-99.0, -196.0], [-98.0, -195.0]],
            [[-94.0, -191.0], [-93.0, -190.0], [-92.0, -189.0]],
            [[-88.0, -185.0], [-87.0, -184.0], [-86.0, -183.0]],
            [[-82.0, -179.0], [-81.0, -178.0], [-80.0, -177.0]]
        ]
    );
    // Test a narrowed version as this uses a layout start_offset.
    let t1 = t1.i(2..)?;
    let s = t1.broadcast_add(&t2.reshape((2, 1))?)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[112.0, 113.0, 114.0], [215.0, 216.0, 217.0]],
            [[118.0, 119.0, 120.0], [221.0, 222.0, 223.0]]
        ]
    );
    let s = t1.t()?.broadcast_add(&t2)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[112.0, 215.0], [113.0, 216.0], [114.0, 217.0]],
            [[118.0, 221.0], [119.0, 222.0], [120.0, 223.0]]
        ]
    );
    let s = t1.broadcast_sub(&t2.reshape((2, 1))?)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[-88.0, -87.0, -86.0], [-185.0, -184.0, -183.0]],
            [[-82.0, -81.0, -80.0], [-179.0, -178.0, -177.0]]
        ]
    );
    let s = t1.t()?.broadcast_sub(&t2)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[-88.0, -185.0], [-87.0, -184.0], [-86.0, -183.0]],
            [[-82.0, -179.0], [-81.0, -178.0], [-80.0, -177.0]]
        ]
    );
    let t3 = Tensor::new(1f32, device)?.broadcast_div(&t2)?;
    let s = t1.broadcast_mul(&t2.reshape((2, 1))?)?;
    let s_div = t1.broadcast_div(&t3.reshape((2, 1))?)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[1200.0, 1300.0, 1400.0], [3000.0, 3200.0, 3400.0]],
            [[1800.0, 1900.0, 2000.0], [4200.0, 4400.0, 4600.0]]
        ]
    );
    assert_eq!(s.to_vec3::<f32>()?, s_div.to_vec3::<f32>()?,);
    let s = t1.t()?.broadcast_mul(&t2)?;
    let s_div = t1.t()?.broadcast_div(&t3)?;
    assert_eq!(
        s.to_vec3::<f32>()?,
        &[
            [[1200.0, 3000.0], [1300.0, 3200.0], [1400.0, 3400.0]],
            [[1800.0, 4200.0], [1900.0, 4400.0], [2000.0, 4600.0]]
        ]
    );
    assert_eq!(s.to_vec3::<f32>()?, s_div.to_vec3::<f32>()?,);
    Ok(())
}

fn repeat_with_zero_factor(device: &Device) -> Result<()> {
    let tensor = Tensor::new(&[[1u32, 2], [3, 4]], device)?;

    let repeated_rows = tensor.repeat((0, 2))?;
    assert_eq!(repeated_rows.dims(), &[0, 4]);
    assert_eq!(repeated_rows.elem_count(), 0);

    let repeated_columns = tensor.repeat((2, 0))?;
    assert_eq!(repeated_columns.dims(), &[4, 0]);
    assert_eq!(repeated_columns.elem_count(), 0);

    Ok(())
}

fn meshgrid_with_empty_axis(device: &Device) -> Result<()> {
    let empty_axis = Tensor::from_vec(Vec::<f32>::new(), 0, device)?;
    let coordinates = Tensor::new(&[10f32, 20., 30.], device)?;

    let grids = Tensor::meshgrid(&[&empty_axis, &coordinates], false)?;
    assert_eq!(grids.len(), 2);
    for grid in grids {
        assert_eq!(grid.dims(), &[0, 3]);
        assert_eq!(grid.elem_count(), 0);
    }

    Ok(())
}

fn zero_dim(device: &Device) -> Result<()> {
    let t = Tensor::zeros((4, 0, 1), DType::F32, device)?;
    assert_eq!(t.dims3()?, (4, 0, 1));
    let t2 = Tensor::zeros((4, 3, 1), DType::F32, device)?;
    let t_cat = Tensor::cat(&[&t, &t2], 1)?;
    assert_eq!(t_cat.dims3()?, (4, 3, 1));
    let t_cat = Tensor::cat(&[&t, &t], 1)?;
    assert_eq!(t_cat.dims3()?, (4, 0, 1));
    let t_unary = t.sqrt()?;
    assert_eq!(t_unary.dims3()?, (4, 0, 1));
    let t_plus = (&t + 1.)?;
    assert_eq!(t_plus.dims3()?, (4, 0, 1));
    let t_mm = t2.matmul(&t.t()?)?;
    assert_eq!(t_mm.dims3()?, (4, 3, 0));
    let t_mm = t.matmul(&t2.t()?)?;
    assert_eq!(t_mm.dims3()?, (4, 0, 3));
    let t_mm = t.t()?.matmul(&t)?;
    assert_eq!(t_mm.dims3()?, (4, 1, 1));
    Ok(())
}

fn sigmoid(device: &Device) -> Result<()> {
    let data = [-3f32, 0., 1., 4.];
    let tensor = Tensor::new(&data, device)?;
    assert_eq!(
        common::to_vec1_round(&tensor.sigmoid()?, 4)?,
        [0.0474, 0.5, 0.7311, 0.982]
    );

    // A 16-bit float is evaluated in F32 and rounded once into its element type.
    let logistic = |x: f32| 1. / (1. + (-x).exp());
    let half = tensor.to_dtype(DType::BF16)?.sigmoid()?;
    assert_eq!(half.dtype(), DType::BF16);
    assert_eq!(
        half.to_vec1::<half::bf16>()?,
        data.map(|x| half::bf16::from_f32(logistic(x)))
    );
    let half = tensor.to_dtype(DType::F16)?.sigmoid()?;
    assert_eq!(
        half.to_vec1::<half::f16>()?,
        data.map(|x| half::f16::from_f32(logistic(x)))
    );

    // The same on a strided input.
    let strided = tensor.reshape((2, 2))?.t()?.sigmoid()?.flatten_all()?;
    assert_eq!(
        common::to_vec1_round(&strided, 4)?,
        [0.0474, 0.7311, 0.5, 0.982]
    );

    // The logistic function of an integer is no integer.
    let counts = Tensor::new(&[1i64, 2], device)?;
    assert!(counts.sigmoid().is_err());
    Ok(())
}

fn view(device: &Device) -> Result<()> {
    // No element is converted: each one keeps its bits.
    let floats = [1f32, -2., 0.5, f32::INFINITY];
    let tensor = Tensor::new(&floats, device)?;
    let bits = tensor.view(DType::U32)?;
    assert_eq!(bits.dtype(), DType::U32);
    assert_eq!(bits.to_vec1::<u32>()?, floats.map(f32::to_bits));
    assert_eq!(bits.view(DType::F32)?.to_vec1::<f32>()?, floats);

    let unsigned = Tensor::new(&[u32::MAX, 1, 0x8000_0000], device)?;
    assert_eq!(
        unsigned.view(DType::I32)?.to_vec1::<i32>()?,
        [-1, 1, i32::MIN]
    );

    // One byte: sign, four bits of exponent biased by seven, three of mantissa.
    let bytes = Tensor::new(&[0x38u8, 0xc0, 0x00], device)?;
    let narrow = bytes.view(DType::F8E4M3)?;
    assert_eq!(narrow.dtype(), DType::F8E4M3);
    assert_eq!(
        narrow.to_dtype(DType::F32)?.to_vec1::<f32>()?,
        [1., -2., 0.]
    );
    assert_eq!(narrow.view(DType::U8)?.to_vec1::<u8>()?, [0x38, 0xc0, 0x00]);

    let words = Tensor::new(&[0x3f80i16, 0x3c00], device)?;
    assert_eq!(
        words.view(DType::BF16)?.to_vec1::<half::bf16>()?[0],
        half::bf16::ONE
    );
    assert_eq!(
        words.view(DType::F16)?.to_vec1::<half::f16>()?[1],
        half::f16::ONE
    );

    let wide = Tensor::new(&[1.5f64, -0.], device)?;
    assert_eq!(
        wide.view(DType::I64)?.to_vec1::<i64>()?,
        [1.5f64.to_bits() as i64, i64::MIN]
    );

    // The result views its elements as the tensor does: the shape, the strides and the start.
    let grid = Tensor::arange(0u32, 12, device)?.reshape((3, 4))?;
    let window = grid.t()?.narrow(0, 1, 2)?;
    let signed = window.view(DType::I32)?;
    assert_eq!(signed.dims(), [2, 3]);
    assert_eq!(signed.stride(), window.stride());
    assert_eq!(signed.to_vec2::<i32>()?, [[1, 5, 9], [2, 6, 10]]);

    // The tensor's own element type is the tensor.
    assert_eq!(
        grid.view(DType::U32)?.to_vec2::<u32>()?,
        grid.to_vec2::<u32>()?
    );

    // An element type of another size reads the last axis as more or fewer elements of the
    // same bytes, and restates the other strides and the start in them.
    let bytes = grid.view(DType::U8)?;
    assert_eq!(bytes.dims(), [3, 16]);
    assert_eq!(bytes.stride(), [16, 1]);
    assert_eq!(
        bytes.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<u8>()?[..4],
        [4, 0, 0, 0]
    );
    let pairs = grid.narrow(1, 2, 2)?.view(DType::I64)?;
    assert_eq!(pairs.dims(), [3, 1]);
    assert_eq!(pairs.stride(), [2, 1]);
    assert_eq!(pairs.layout().start_offset(), 1);
    assert_eq!(
        pairs.flatten_all()?.to_vec1::<i64>()?,
        [2 | 3 << 32, 6 | 7 << 32, 10 | 11 << 32]
    );

    // A broadcast view stays one: read as wider elements it reaches the bytes of its source.
    let row = Tensor::new(&[1u8, 0, 0, 0], device)?.broadcast_as((3, 4))?;
    let words = row.view(DType::U32)?;
    assert_eq!(words.dims(), [3, 1]);
    assert_eq!(words.stride(), [0, 1]);
    assert_eq!(words.to_vec2::<u32>()?, [[1], [1], [1]]);

    // A last axis that is not contiguous, or extents that group into no whole wider element,
    // cannot be read as another size; nor can an element type narrower than a byte.
    assert!(grid.t()?.view(DType::U8).is_err());
    assert!(grid.narrow(1, 0, 3)?.view(DType::I64).is_err());
    assert!(grid.narrow(1, 1, 2)?.view(DType::I64).is_err());
    assert!(grid.view(DType::F4).is_err());
    Ok(())
}

/// The bytes `tensor` writes out.
fn written(tensor: &Tensor) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    tensor.write_bytes(&mut bytes)?;
    Ok(bytes)
}

/// An F4 tensor holds the packed bytes it was built from, two elements to a byte, and writes
/// them out as they were. No host element type holds one element, so it computes nothing and
/// no layout addresses a single element.
fn packed_f4_keeps_its_bytes(device: &Device) -> Result<()> {
    let bytes = [0x12u8, 0x34, 0xab];
    let t = Tensor::from_raw_buffer(&bytes, DType::F4, &[6], device)?;
    assert!(t.device().same_device(device));
    assert_eq!(t.dtype(), DType::F4);
    assert_eq!(t.dims(), [6]);

    let on_cpu = t.to_device(&Device::Cpu)?;
    {
        let (storage, _) = on_cpu.storage_and_layout();
        let Storage::Cpu(CpuStorage::F4(data)) = &*storage else {
            panic!("expected a packed F4 cpu storage")
        };
        assert_eq!(data, &bytes);
    }
    assert_eq!(written(&t)?, bytes);

    // An odd count leaves half of the last byte unused; the bytes are the shape's.
    let odd = Tensor::from_raw_buffer(&bytes, DType::F4, &[5], device)?;
    assert_eq!(written(&odd)?, bytes);
    assert!(Tensor::from_raw_buffer(&bytes, DType::F4, &[4], device).is_err());
    assert!(Tensor::from_raw_buffer(&bytes, DType::F4, &[7], device).is_err());

    // All bits clear is an F4 zero; no scalar is an F4 one.
    assert_eq!(written(&Tensor::zeros(5, DType::F4, device)?)?, [0; 3]);
    assert!(Tensor::ones(5, DType::F4, device).is_err());

    // No arithmetic, conversion or copy of single elements.
    assert!(t.affine(2., 0.).is_err());
    assert!(t.exp().is_err());
    assert!(t.to_dtype(DType::F32).is_err());
    assert!(t.reshape((2, 3))?.t()?.contiguous().is_err());
    assert!(written(&t.narrow(0, 0, 2)?).is_err());
    Ok(())
}

/// Sums of 16-bit floats accumulate in F32 and round once. Accumulated in the element type, a
/// sum stops growing as soon as a term is below half of its last place: the cases below would
/// then stop far short of 65536 for the ones and give 1 for each column.
fn half_precision_sums(device: &Device) -> Result<()> {
    // BF16 holds eight significant bits and F16 eleven: past 256 and 2048 an added one is
    // lost. The counts are far enough past those that a loop keeping a few partial sums in
    // the element type would lose ones as well; the F16 count stays below its largest value.
    for (dtype, count) in [(DType::BF16, 65536), (DType::F16, 32768)] {
        let ones = Tensor::ones(count, dtype, device)?;
        let total = ones.sum_all()?.to_dtype(DType::F32)?;
        assert_eq!(total.to_scalar::<f32>()?, count as f32, "{dtype:?}");
    }

    // A one followed by 64 terms a quarter of its last place: together they are 64 quarters.
    for (dtype, term, expected) in [
        (DType::BF16, 2f32.powi(-9), 1.125f32),
        (DType::F16, 2f32.powi(-12), 1.015625),
    ] {
        let mut column = vec![term; 65];
        column[0] = 1.;
        let column = Tensor::from_vec(column, (65, 1), device)?.to_dtype(dtype)?;
        let columns = Tensor::cat(&[&column, &column], 1)?;

        // Along the first axis of a contiguous tensor, along the last one of its transpose,
        // and along the last one of a contiguous tensor.
        let sums = columns.sum(0)?.to_dtype(DType::F32)?;
        assert_eq!(sums.to_vec1::<f32>()?, [expected; 2], "{dtype:?}");
        let sums = columns.t()?.sum(1)?.to_dtype(DType::F32)?;
        assert_eq!(sums.to_vec1::<f32>()?, [expected; 2], "{dtype:?}");
        let sums = columns.t()?.contiguous()?.sum_keepdim(1)?;
        assert_eq!(sums.dtype(), dtype);
        assert_eq!(
            sums.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            [[expected], [expected]],
            "{dtype:?}"
        );
    }
    Ok(())
}

test_device!(sigmoid);
test_device!(view);
test_device!(packed_f4_keeps_its_bytes);
test_device!(half_precision_sums);
test_device!(cmp);
test_device!(broadcasting);
test_device!(index_select);
test_device!(index_add);
test_device!(gather);
test_device!(scatter);
test_device!(slice_scatter);
test_device!(repeat_with_zero_factor);
test_device!(meshgrid_with_empty_axis);
test_device!(zero_dim);

fn tensor_send_sync(device: &Device) -> Result<()> {
    let tensor = Tensor::new(vec![1.0f32, 2.0, 3.0], device)?;

    let threads: Vec<_> = (0..10)
        .map(|_| {
            let tensor = tensor.clone();
            std::thread::spawn(move || {
                let new = tensor.add(&tensor).unwrap();
                let result: Vec<f32> = new.to_vec1().unwrap();
                assert_eq!(result, vec![2.0f32, 4.0, 6.0]);
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    let result: Vec<f32> = tensor.to_vec1().unwrap();
    assert_eq!(result, vec![1.0f32, 2.0, 3.0]);

    let tensor = Tensor::new(vec![1.0f32, 2.0, 3.0], device)?;
    tensor.device().synchronize().unwrap();

    let new = std::thread::spawn(move || {
        let new = tensor.add(&tensor).unwrap();
        new.device().synchronize().unwrap();
        new
    })
    .join()
    .unwrap();
    let result: Vec<f32> = new.to_vec1().unwrap();
    assert_eq!(result, vec![2.0f32, 4.0, 6.0]);

    Ok(())
}
test_device!(tensor_send_sync);

#[test]
fn pad_with_same() -> Result<()> {
    let t = Tensor::arange(1f32, 5f32, &Device::Cpu)?.reshape((2, 2))?;
    let t0 = t.pad_with_same(0, 1, 2)?;
    assert_eq!(
        t0.to_vec2::<f32>()?,
        [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [3.0, 4.0]]
    );
    let t1 = t.pad_with_same(1, 1, 2)?;
    assert_eq!(
        t1.to_vec2::<f32>()?,
        [[1.0, 1.0, 2.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0, 4.0]]
    );
    Ok(())
}

#[test]
fn a_shape_hashes_by_its_dimensions() {
    use std::collections::HashSet;
    use tensor::Shape;

    let shapes: HashSet<Shape> = [
        Shape::from((2, 3)),
        Shape::from(vec![2, 3]),
        Shape::from((3, 2)),
        Shape::from(6),
        Shape::from(()),
    ]
    .into_iter()
    .collect();

    assert_eq!(shapes.len(), 4);
    assert!(shapes.contains(&Shape::from_dims(&[2, 3])));
    assert!(!shapes.contains(&Shape::from_dims(&[1, 6])));
}

#[test]
fn i64_abs() -> Result<()> {
    let t = Tensor::new(&[-42i64, 1337], &Device::Cpu)?;
    let t = t.abs()?;
    assert_eq!(t.to_vec1::<i64>()?, [42, 1337]);
    Ok(())
}

#[test]
fn tril_triu_eye() -> Result<()> {
    let t = Tensor::tril2(4, DType::F32, &Device::Cpu)?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0]
        ],
    );
    let t = Tensor::triu2(4, DType::F32, &Device::Cpu)?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0]
        ]
    );
    let t = Tensor::eye(4, DType::F32, &Device::Cpu)?;
    assert_eq!(
        t.to_vec2::<f32>()?,
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ]
    );
    Ok(())
}

#[test]
fn cumsum() -> Result<()> {
    let t = &[3f32, 1., 4., 1., 5.];
    let t = Tensor::new(t, &Device::Cpu)?;
    assert_eq!(t.cumsum(0)?.to_vec1::<f32>()?, [3., 4., 8., 9., 14.]);
    let t = t.unsqueeze(1)?;
    assert_eq!(
        t.cumsum(0)?.to_vec2::<f32>()?,
        [[3.0], [4.0], [8.0], [9.0], [14.0]]
    );
    assert_eq!(
        t.cumsum(1)?.to_vec2::<f32>()?,
        [[3.0], [1.0], [4.0], [1.0], [5.0]]
    );
    let t = &[[3f32, 1., 4., 1., 5.], [2., 1., 7., 8., 2.]];
    let t = Tensor::new(t, &Device::Cpu)?;
    assert_eq!(
        t.cumsum(1)?.to_vec2::<f32>()?,
        [[3.0, 4.0, 8.0, 9.0, 14.0], [2.0, 3.0, 10.0, 18.0, 20.0]],
    );
    assert_eq!(
        t.cumsum(0)?.to_vec2::<f32>()?,
        [[3.0, 1.0, 4.0, 1.0, 5.0], [5.0, 2.0, 11.0, 9.0, 7.0]]
    );
    Ok(())
}

/// A helper function for floating point comparison. Both a and b must be 1D Tensor and contains the same amount of data.
/// Assertion passes if the difference of all pairs of a and b is smaller than epsilon.
fn assert_close(a: &Tensor, b: &Tensor, epsilon: f64) -> Result<()> {
    let a_vec: Vec<f64> = a.to_vec1()?;
    let b_vec: Vec<f64> = b.to_vec1()?;

    assert_eq!(a_vec.len(), b_vec.len());
    for (a, b) in a_vec.iter().zip(b_vec.iter()) {
        assert!((a - b).abs() < epsilon);
    }
    Ok(())
}

#[test]
fn log_sum_exp() -> Result<()> {
    let input = Tensor::new(
        &[
            [[1f64, 2., 3.], [4., 5., 6.]],
            [[-1000.0, -999.0, -1001.0], [1000.0, 999.0, 1001.0]],
        ],
        &Device::Cpu,
    )?;

    let output = input.log_sum_exp(D::Minus1)?;
    // The expectations obtained from pytorch.
    let expected = Tensor::new(&[[3.4076, 6.4076], [-998.5924, 1001.4076]], &Device::Cpu)?;
    assert_eq!(output.dims(), expected.dims());
    assert_close(&output.flatten_all()?, &expected.flatten_all()?, 0.00001)?;

    assert_eq!(
        input.log_sum_exp((0, 1))?.to_vec1::<f64>()?,
        [1000.0, 999.0, 1001.0]
    );
    assert_eq!(
        input.log_sum_exp(())?.to_vec3::<f64>()?,
        input.to_vec3::<f64>()?
    );

    Ok(())
}

#[test]
fn pow() -> Result<()> {
    let lhs = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let rhs = (&lhs - 2.)?;
    let res = lhs.pow(&rhs)?;
    assert_eq!(
        common::to_vec2_round(&res, 3)?,
        [[1.0, 1.0, 3.0], [16.0, 125.0, 1296.0]]
    );
    Ok(())
}

#[test]
fn test_flip_1d() -> Result<()> {
    // 1D: [0, 1, 2, 3, 4]
    let t = Tensor::arange(0.0, 5.0, &Device::Cpu)?.reshape((5,))?;
    let flipped = t.flip(&[0])?;
    // Expected: [4, 3, 2, 1, 0]
    let expected = Tensor::from_vec(vec![4.0, 3.0, 2.0, 1.0, 0.0], (5,), &Device::Cpu)?;
    common::assert_tensor_eq(&flipped, &expected)?;
    Ok(())
}

#[test]
fn test_flip_2d() -> Result<()> {
    // 2D:
    // [[0, 1, 2],
    //  [3, 4, 5]]
    let t = Tensor::arange(0.0, 6.0, &Device::Cpu)?.reshape((2, 3))?;
    let flipped = t.flip(&[0, 1])?;
    // Expected:
    // [[5, 4, 3],
    //  [2, 1, 0]]
    let expected = Tensor::from_vec(vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0], (2, 3), &Device::Cpu)?;
    common::assert_tensor_eq(&flipped, &expected)?;
    Ok(())
}

#[test]
fn test_flip_3d_channels() -> Result<()> {
    // 3D:
    // [[[0,1,2],
    //   [3,4,5]],
    //
    //  [[6,7,8],
    //   [9,10,11]]]
    let t = Tensor::arange(0.0, 12.0, &Device::Cpu)?.reshape((2, 2, 3))?;
    let flipped = t.flip(&[2])?;
    // Expected:
    // [[[2,1,0],
    //   [5,4,3]],
    //
    //  [[8,7,6],
    //   [11,10,9]]]
    let expected = Tensor::from_vec(
        vec![2.0, 1.0, 0.0, 5.0, 4.0, 3.0, 8.0, 7.0, 6.0, 11.0, 10.0, 9.0],
        (2, 2, 3),
        &Device::Cpu,
    )?;
    common::assert_tensor_eq(&flipped, &expected)?;
    Ok(())
}

#[test]
fn tensor_from_data_validates_concrete_shape() -> Result<()> {
    let values = [1f32, 2., 3., 4.];

    assert!(Tensor::from_slice(&values, (2, 2, 2), &Device::Cpu).is_err());
    assert!(Tensor::from_slice(&values, (2, 1), &Device::Cpu).is_err());
    assert!(Tensor::from_vec(values.to_vec(), (2, 2, 2), &Device::Cpu).is_err());
    assert!(Tensor::from_vec(values.to_vec(), (2, 1), &Device::Cpu).is_err());

    let tensor = Tensor::from_slice(&values, (2, 2), &Device::Cpu)?;
    assert_eq!(tensor.dims(), &[2, 2]);

    let tensor = Tensor::from_vec(values.to_vec(), ((), 2), &Device::Cpu)?;
    assert_eq!(tensor.dims(), &[2, 2]);

    let empty: &[f32] = &[];
    let tensor = Tensor::from_slice(empty, (0, 3), &Device::Cpu)?;
    assert_eq!(tensor.dims(), &[0, 3]);

    Ok(())
}

#[test]
fn tensor_new() -> Result<()> {
    let t1 = Tensor::new(vec![1f32, 2.0, 3.0], &Device::Cpu)?;
    assert_eq!(t1.to_vec1::<f32>()?, [1.0, 2.0, 3.0]);
    let t2 = Tensor::new(vec![vec![1f32, 2., 3.], vec![4., 5., 6.]], &Device::Cpu)?;
    assert_eq!(t2.to_vec2::<f32>()?, [[1., 2., 3.], [4., 5., 6.]]);
    let t3 = Tensor::new(
        vec![
            vec![vec![1f32, 2., 3.], vec![4., 5., 6.]],
            vec![vec![3f32, 1., 4.], vec![1., 5., 9.]],
        ],
        &Device::Cpu,
    )?;
    assert_eq!(
        t3.to_vec3::<f32>()?,
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[3.0, 1.0, 4.0], [1.0, 5.0, 9.0]]
        ]
    );
    Ok(())
}

#[test]
fn tensor_norm() -> Result<()> {
    let t = Tensor::new(&[[3., 4.], [0., 0.]], &Device::Cpu)?;
    let norm = t.norm()?;
    assert_eq!(norm.to_scalar::<f64>()?, 5.);
    Ok(())
}
