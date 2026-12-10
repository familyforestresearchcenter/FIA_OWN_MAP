from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TodoItem:
    title: str
    details: tuple[str, ...]


TODO_GROUPS: dict[str, tuple[TodoItem, ...]] = {
    "Data acquisition": (
        TodoItem(
            title="Automate reference-layer downloads",
            details=(
                "Download NLCD, TCC, PAD, and Indigenous source layers.",
                "Include NLCD and TCC confidence layers alongside the primary rasters.",
                "Document source URLs, versions, and local staging paths used by the pipeline.",
            ),
        ),
        TodoItem(
            title="Locate confusion-matrix references",
            details=(
                "Find published or official confusion matrices for NLCD and TCC.",
                "Capture enough provenance to support later error-propagation logic.",
            ),
        ),
    ),
    "Error analysis": (
        TodoItem(
            title="Integrate landcover uncertainty analysis",
            details=(
                "Thread NLCD, TCC, and confidence/error references into the pipeline design.",
                "Define where uncertainty metrics should be computed and stored.",
            ),
        ),
        TodoItem(
            title="Add per-class state sampling outputs",
            details=(
                "Create random sampling outputs per ownership or landcover class per state.",
                "Keep the sampling design suitable for review and QA workflows.",
            ),
        ),
        TodoItem(
            title="Plan interpolated unknown-area national layer",
            details=(
                "Add a companion national output that interpolates or fills unknown areas.",
                "Keep the original unknown-aware output separate from the interpolated product.",
            ),
        ),
    ),
    "Documentation and presentation": (
        TodoItem(
            title="Update package and project READMEs",
            details=(
                "Refresh the current READMEs to reflect the new raster, uncertainty, and download work.",
            ),
        ),
        TodoItem(
            title="Write an end-to-end pipeline README",
            details=(
                "Document the full pipeline from inputs through outputs.",
                "List every referenced input dataset and where it enters the workflow.",
            ),
        ),
        TodoItem(
            title="Create symbology-group reference space",
            details=(
                "Add a home for new symbology groups.",
                "Store hexadecimal color codes with the group definitions.",
            ),
        ),
        TodoItem(
            title="Sum the pixels by ownership class",
            details=(
                "Once 2025 is done, lets sum the pixels by ownership class.",
            ),
        ),
        TodoItem(
            title="We are going to interpolate the final national layer",
            details=(
                    "Brett want to interpolate unknown pixels",
                    "We are going to do this on the collapse national layer",
                    "In this way we free up a lot of codes to be able to still encode interpolated pixels",
                    "We are going to do our error analysis on these final layer.",
            ),
        ),
        TodoItem(
            title="Scope out error analyis on collapsed versions of the encoded data",
            details=(
                    "When we are doing our error analysis on the collapsed versions, we need to scope out an appropriate methodology"
            ),
        ),
        TodoItem(
            title="Estimate accuracy for interpolated pixels",
            details=(
                "We can intentionally mask known pixels as unknonwn",
                "interpolate these artifical unknowns",
                "crossvalidate with thier true labels",
                "maybe do both a global value and a value per code"
            ),
        ),
        TodoItem(
            title="Add a run technical-report step after national stitching",
            details=(
                "Ingest the state and stitch pipeline logs and curate an end-of-run technical report.",
                "Cover logging sources, warnings and errors, per-state estimates, and final layer metrics.",
                "Report runtimes per state and accumulated, with graphs.",
            ),
        ),
    ),
}


def main() -> None:
    print("Ownership Pipeline Refactor TODO")
    print("=" * 32)
    for group_name, items in TODO_GROUPS.items():
        print(f"\n{group_name}")
        print("-" * len(group_name))
        for index, item in enumerate(items, start=1):
            print(f"{index}. {item.title}")
            for detail in item.details:
                print(f"   - {detail}")


if __name__ == "__main__":
    main()