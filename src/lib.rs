use std::fmt;

use image::{DynamicImage, RgbImage};
use ndarray::Array4;
use ort::session::{Session, builder::GraphOptimizationLevel};
use palette::{FromColor, IntoColor, Lab, LinSrgb, Srgb, cast::FromComponents};

#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<ndarray::ShapeError> for Error {
    fn from(e: ndarray::ShapeError) -> Self {
        Self(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub const MODEL_SIZE: u32 = 256;

pub fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Load the input image, extract original L (luminance) channel, and create 3-channel grayscale.
pub fn preprocess_image(path: &str) -> Result<(DynamicImage, Vec<f32>)> {
    let img = image::open(path).map_err(|e| Error(format!("Failed to open image: {path}: {e}")))?;
    let rgb_img = img.to_rgb8();

    // Extract original L channel from LAB color space for later recombination
    let raw = rgb_img.as_raw();
    let srgb_pixels: &[Srgb<u8>] = <&[Srgb<u8>]>::from_components(raw.as_slice());
    let original_lab_l: Vec<f32> = srgb_pixels
        .iter()
        .map(|srgb| {
            let linear = srgb.into_format::<f32>().into_linear();
            let lab: Lab = linear.into_color();
            lab.l
        })
        .collect();

    // Convert to grayscale, then back to 3-channel RGB (strips color info)
    let gray = img.to_luma8();
    let gray_rgb =
        DynamicImage::ImageRgb8(RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
            let luma = gray.get_pixel(x, y).0[0];
            image::Rgb([luma, luma, luma])
        }));

    Ok((gray_rgb, original_lab_l))
}

/// Resize grayscale image to MODEL_SIZE square and convert to NCHW f32 tensor (values 0-255).
pub fn prepare_tensor(gray_rgb: &DynamicImage) -> Array4<f32> {
    let resized = gray_rgb.resize_exact(
        MODEL_SIZE,
        MODEL_SIZE,
        image::imageops::FilterType::Lanczos3,
    );
    let rgb = resized.to_rgb8();
    let size = MODEL_SIZE as usize;

    let mut tensor = Array4::<f32>::zeros((1, 3, size, size));
    for y in 0..size {
        for x in 0..size {
            let pixel = rgb.get_pixel(x as u32, y as u32);
            tensor[[0, 0, y, x]] = pixel.0[0] as f32;
            tensor[[0, 1, y, x]] = pixel.0[1] as f32;
            tensor[[0, 2, y, x]] = pixel.0[2] as f32;
        }
    }

    tensor
}

/// Run ONNX inference on the input tensor and return the output tensor.
pub fn run_inference(model_path: &str, input: &Array4<f32>) -> Result<Array4<f32>> {
    let threads = num_cpus();
    let mut session = Session::builder()
        .map_err(|e| Error(format!("Failed to create session builder: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| Error(format!("Failed to set optimization level: {e}")))?
        .with_intra_threads(threads)
        .map_err(|e| Error(format!("Failed to set intra threads: {e}")))?
        .commit_from_file(model_path)
        .map_err(|e| Error(format!("Failed to load ONNX model {model_path}: {e}")))?;

    let input_ref = ort::value::TensorRef::from_array_view(input)
        .map_err(|e| Error(format!("Failed to create input tensor: {e}")))?;
    let outputs = session
        .run(ort::inputs![input_ref])
        .map_err(|e| Error(format!("Inference failed: {e}")))?;

    let output_view = outputs[0]
        .try_extract_array::<f32>()
        .map_err(|e| Error(format!("Failed to extract output: {e}")))?;
    let shape = output_view.shape();

    let owned = Array4::<f32>::from_shape_vec(
        (shape[0], shape[1], shape[2], shape[3]),
        output_view.iter().copied().collect(),
    )?;

    Ok(owned)
}

/// Convert model output back to an image, merging original luminance with predicted chrominance.
pub fn postprocess(
    output: &Array4<f32>,
    original_lab_l: &[f32],
    orig_width: u32,
    orig_height: u32,
) -> Result<DynamicImage> {
    let h = output.shape()[2];
    let w = output.shape()[3];

    // CHW -> HWC, clamp to 0-255, cast to u8
    let mut rgb_buf = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            rgb_buf[idx] = output[[0, 0, y, x]].clamp(0.0, 255.0) as u8;
            rgb_buf[idx + 1] = output[[0, 1, y, x]].clamp(0.0, 255.0) as u8;
            rgb_buf[idx + 2] = output[[0, 2, y, x]].clamp(0.0, 255.0) as u8;
        }
    }

    let colorized_img = RgbImage::from_raw(w as u32, h as u32, rgb_buf)
        .ok_or_else(|| Error("Failed to create image from model output".into()))?;

    // Resize back to original dimensions and apply light blur to smooth color artifacts
    let colorized = DynamicImage::ImageRgb8(colorized_img)
        .resize_exact(
            orig_width,
            orig_height,
            image::imageops::FilterType::Lanczos3,
        )
        .blur(4.0);

    // Merge: original L (luminance/detail) + predicted A,B (chrominance/color)
    let colorized_rgb = colorized.to_rgb8();
    let colorized_pixels: &[Srgb<u8>] =
        <&[Srgb<u8>]>::from_components(colorized_rgb.as_raw().as_slice());

    let total_pixels = (orig_width * orig_height) as usize;
    let mut result_buf = vec![0u8; total_pixels * 3];

    for i in 0..total_pixels {
        let colorized_linear = colorized_pixels[i].into_format::<f32>().into_linear();
        let colorized_lab: Lab = colorized_linear.into_color();

        let merged_lab = Lab::new(original_lab_l[i], colorized_lab.a, colorized_lab.b);

        let merged_linear: LinSrgb<f32> = FromColor::from_color(merged_lab);
        let merged_srgb: Srgb<f32> = Srgb::from_linear(merged_linear);
        let merged_u8: Srgb<u8> = merged_srgb.into_format();

        result_buf[i * 3] = merged_u8.red;
        result_buf[i * 3 + 1] = merged_u8.green;
        result_buf[i * 3 + 2] = merged_u8.blue;
    }

    let result_img = RgbImage::from_raw(orig_width, orig_height, result_buf)
        .ok_or_else(|| Error("Failed to create result image".into()))?;

    Ok(DynamicImage::ImageRgb8(result_img))
}
