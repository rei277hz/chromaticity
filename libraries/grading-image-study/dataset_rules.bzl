load("//build_defs:artifacts.bzl", "generate", "source_tree")

def selected_dataset_targets(dataset_name):
    if dataset_name:
        source_tree(
            name = "dataset",
            srcs = {
                path[len("datasets/" + dataset_name + "/"):]: path
                for path in glob(["datasets/" + dataset_name + "/*"])
            },
        )

        generate(
            name = "analysis",
            args = ["--input-dir", "$(location :dataset)"],
            outputs = {
                "report": "study.md",
                "summary": "summary.csv",
                "saturation_coordinate_trends": "saturation-coordinate-trends.csv",
                "chroma_coordinate_trends": "chroma-coordinate-trends.csv",
                "undefined_saturation": "undefined-saturation.csv",
                "lightness_plot": "lightness-change-heatmaps.png",
                "saturation_plot": "saturation-change-heatmaps.png",
                "saturation_binned_plot": "saturation-lightness-binned.png",
                "chroma_binned_plot": "chroma-lightness-binned.png",
                "data": "analysis.json",
                "pixel_trends": "pixel-trends.npz",
            },
            tool = ":study_tool",
        )
