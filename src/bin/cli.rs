use clap::Parser;

#[derive(Parser)]
#[command(
    name = "deoldify",
    about = "Colorize grayscale images using DeOldify ONNX models"
)]
struct Args {
    /// Path to the input grayscale image
    #[arg(short, long)]
    input: String,

    /// Path to save the colorized output image
    #[arg(short, long)]
    output: String,

    /// Path to the ONNX model file
    #[arg(short, long)]
    model: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    eprintln!(
        "Colorizing {} (model input: {}x{})",
        args.input,
        deoldify::MODEL_SIZE,
        deoldify::MODEL_SIZE
    );

    eprintln!("Loading and preprocessing image...");
    let (gray_rgb, original_lab_l) = deoldify::preprocess_image(&args.input)?;
    let (orig_width, orig_height) = (gray_rgb.width(), gray_rgb.height());

    eprintln!("Preparing input tensor...");
    let input_tensor = deoldify::prepare_tensor(&gray_rgb);

    eprintln!("Running inference...");
    let output_tensor = deoldify::run_inference(&args.model, &input_tensor)?;

    eprintln!("Postprocessing...");
    let result = deoldify::postprocess(&output_tensor, &original_lab_l, orig_width, orig_height)?;

    result
        .save(&args.output)
        .map_err(|e| format!("Failed to save output image: {}: {e}", args.output))?;

    eprintln!("Colorized image saved to {}", args.output);
    Ok(())
}
