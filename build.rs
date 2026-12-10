fn main() {
    // ciemny motyw standardowych kontrolek (ComboBox, Slider, SpinBox, CheckBox)
    let config = slint_build::CompilerConfiguration::new().with_style("fluent-dark".into());
    slint_build::compile_with_config("app.slint", config).unwrap();
}
