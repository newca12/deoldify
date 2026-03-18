use std::path::{Path, PathBuf};
use std::sync::Arc;

use iced::widget::image as iced_image;
use iced::widget::{Space, button, column, container, row, text};
use iced::{Center, Element, Fill, Task, Theme};
use image::DynamicImage;

fn main() -> iced::Result {
    // Workaround for a known Wayland/Winit bug where maximizing the window
    // leaves a ghost border or shadow artifact from the client-side decorations.
    unsafe {
        std::env::remove_var("WAYLAND_DISPLAY");
    }

    iced::application(App::new, App::update, App::view)
        .title("DeOldify")
        .theme(Theme::Dark)
        .window_size((1000.0, 700.0))
        .transparent(false)
        .run()
}

struct App {
    model_path: Option<PathBuf>,
    input_path: Option<PathBuf>,
    original_handle: Option<iced_image::Handle>,
    result_handle: Option<iced_image::Handle>,
    result_image: Option<Arc<DynamicImage>>,
    processing: bool,
    status: String,
}

#[derive(Debug, Clone)]
enum Message {
    SelectModel,
    ModelSelected(Option<PathBuf>),
    OpenImage,
    ImageOpened(Option<PathBuf>),
    Colorize,
    ColorizeComplete(Result<Arc<DynamicImage>, String>),
    SaveOutput,
    OutputSaved(Option<PathBuf>),
}

impl App {
    fn new() -> (Self, Task<Message>) {
        (
            Self {
                model_path: None,
                input_path: None,
                original_handle: None,
                result_handle: None,
                result_image: None,
                processing: false,
                status: "Select a model and an image to begin.".into(),
            },
            Task::none(),
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::SelectModel => Task::perform(
                async {
                    rfd::AsyncFileDialog::new()
                        .add_filter("ONNX model", &["onnx"])
                        .set_title("Select DeOldify ONNX Model")
                        .pick_file()
                        .await
                        .map(|h| h.path().to_path_buf())
                },
                Message::ModelSelected,
            ),

            Message::ModelSelected(path) => {
                if let Some(p) = path {
                    self.status = format!("Model: {}", p.display());
                    self.model_path = Some(p);
                }
                Task::none()
            }

            Message::OpenImage => Task::perform(
                async {
                    rfd::AsyncFileDialog::new()
                        .add_filter("Images", &["jpg", "jpeg", "png", "bmp", "tiff", "webp"])
                        .set_title("Select Input Image")
                        .pick_file()
                        .await
                        .map(|h| h.path().to_path_buf())
                },
                Message::ImageOpened,
            ),

            Message::ImageOpened(path) => {
                if let Some(p) = path {
                    match image::open(&p) {
                        Ok(img) => {
                            self.original_handle = Some(dynamic_to_handle(&img));
                            self.input_path = Some(p);
                            self.result_handle = None;
                            self.result_image = None;
                            self.status = "Image loaded. Click Colorize to process.".into();
                        }
                        Err(e) => {
                            self.status = format!("Failed to load image: {e}");
                        }
                    }
                }
                Task::none()
            }

            Message::Colorize => {
                let model = self.model_path.clone().unwrap();
                let input = self.input_path.clone().unwrap();
                self.processing = true;
                self.status = "Colorizing... (this takes a few seconds)".into();
                Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || colorize(&input, &model))
                            .await
                            .unwrap()
                            .map(Arc::new)
                            .map_err(|e| e.to_string())
                    },
                    Message::ColorizeComplete,
                )
            }

            Message::ColorizeComplete(result) => {
                self.processing = false;
                match result {
                    Ok(img) => {
                        self.result_handle = Some(dynamic_to_handle(&img));
                        self.result_image = Some(img);
                        self.status = "Done! You can save the result.".into();
                    }
                    Err(e) => {
                        self.status = format!("Colorization failed: {e}");
                    }
                }
                Task::none()
            }

            Message::SaveOutput => {
                let img = self.result_image.clone().unwrap();
                Task::perform(
                    async move {
                        let handle = rfd::AsyncFileDialog::new()
                            .add_filter("PNG", &["png"])
                            .add_filter("JPEG", &["jpg", "jpeg"])
                            .set_title("Save Colorized Image")
                            .save_file()
                            .await;
                        if let Some(h) = handle {
                            let path = h.path().to_path_buf();
                            let _ = img.save(&path);
                            Some(path)
                        } else {
                            None
                        }
                    },
                    Message::OutputSaved,
                )
            }

            Message::OutputSaved(path) => {
                if let Some(p) = path {
                    self.status = format!("Saved to {}", p.display());
                }
                Task::none()
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        // Top bar: model selection
        let model_label = match &self.model_path {
            Some(p) => text(p.display().to_string()),
            None => text("No model selected"),
        };
        let top_bar = row![
            button("Select Model").on_press(Message::SelectModel),
            model_label,
        ]
        .spacing(10)
        .align_y(Center);

        // Image panels
        let left_panel = if let Some(handle) = &self.original_handle {
            container(
                column![
                    text("Original").size(16),
                    iced_image(handle.clone())
                        .content_fit(iced::ContentFit::Contain)
                        .width(Fill)
                        .height(Fill),
                ]
                .spacing(5),
            )
        } else {
            container(column![text("No image loaded").size(14)].align_x(Center))
        }
        .width(Fill)
        .height(Fill)
        .center(Fill);

        let right_panel = if let Some(handle) = &self.result_handle {
            container(
                column![
                    text("Colorized").size(16),
                    iced_image(handle.clone())
                        .content_fit(iced::ContentFit::Contain)
                        .width(Fill)
                        .height(Fill),
                ]
                .spacing(5),
            )
        } else {
            container(
                column![text(if self.processing { "Processing..." } else { "" }).size(14)]
                    .align_x(Center),
            )
        }
        .width(Fill)
        .height(Fill)
        .center(Fill);

        let panels = row![left_panel, right_panel].spacing(10);

        // Bottom bar: actions + status
        let open_btn = button("Open Image").on_press(Message::OpenImage);

        let can_colorize =
            self.model_path.is_some() && self.input_path.is_some() && !self.processing;
        let colorize_btn = if can_colorize {
            button("Colorize").on_press(Message::Colorize)
        } else {
            button("Colorize")
        };

        let save_btn = if self.result_image.is_some() {
            button("Save Result").on_press(Message::SaveOutput)
        } else {
            button("Save Result")
        };

        let bottom_bar = row![
            open_btn,
            colorize_btn,
            save_btn,
            Space::new().width(Fill),
            text(&self.status),
        ]
        .spacing(10)
        .align_y(Center);

        // Root layout
        container(column![top_bar, panels, bottom_bar].spacing(10).padding(15))
            .width(Fill)
            .height(Fill)
            .into()
    }
}

fn dynamic_to_handle(img: &DynamicImage) -> iced_image::Handle {
    let rgba = img.to_rgba8();
    iced_image::Handle::from_rgba(rgba.width(), rgba.height(), rgba.into_raw())
}

fn colorize(input_path: &Path, model_path: &Path) -> deoldify::Result<DynamicImage> {
    let path_str = input_path.to_string_lossy();
    let (gray_rgb, lab_l) = deoldify::preprocess_image(&path_str)?;
    let (w, h) = (gray_rgb.width(), gray_rgb.height());
    let tensor = deoldify::prepare_tensor(&gray_rgb);
    let output = deoldify::run_inference(&model_path.to_string_lossy(), &tensor)?;
    deoldify::postprocess(&output, &lab_l, w, h)
}
