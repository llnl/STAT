"""Open a generated STAT call graph in an installed launcher and exercise the GUI."""

from math import isclose
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

from gi.repository import GLib


# Ranks 0 and 1 share main. Only rank 0 reaches work under the left branch.
SAMPLE_DOT = """\
digraph G {
    0 [label="/"];
    1 [function="main", source="serial.c", line="42"];
    2 [function="left"];
    3 [function="work"];
    4 [function="right"];
    0 -> 1 [bv="[0-1]"];
    1 -> 2 [bv="[0]"];
    2 -> 3 [bv="[0]"];
    1 -> 4 [bv="[1]"];
}
"""

EXPECTED_NODES = ["/", "left", "main@serial.c:42", "right", "work"]
# Each edge records its source, destination, and ranks.
EXPECTED_EDGES = [
    ("/", "main@serial.c:42", "[0-1]"),
    ("left", "work", "[0]"),
    ("main@serial.c:42", "left", "[0]"),
    ("main@serial.c:42", "right", "[1]"),
]


def check_graph(graph, path):
    """Check the active filename and graph contents before and after saving."""
    nodes = sorted(node.attrs["label"] for node in graph.nodes)
    edges = sorted(
        (edge.src.attrs["label"], edge.dst.attrs["label"], edge.attrs["bv"])
        for edge in graph.edges
    )
    if graph.cur_filename != str(path) or nodes != EXPECTED_NODES or edges != EXPECTED_EDGES:
        raise RuntimeError(f"Unexpected graph for {path}: nodes={nodes}, edges={edges}")


def check_collapse_and_expand(window, graph):
    """Verify that collapsing and expanding affects only the left branch."""
    nodes = {node.attrs["label"]: node for node in graph.nodes}

    # Collapsing left should hide work and its incoming edge only.
    window.manipulate_cb(None, "Collapse", nodes["left"])
    hidden_nodes = {label for label, node in nodes.items() if node.hide}
    hidden_edges = [edge for edge in graph.edges if edge.hide]
    if hidden_nodes != {"work"} or hidden_edges != [nodes["work"].in_edge]:
        raise RuntimeError(f"Collapse hid unexpected nodes or edges: nodes={hidden_nodes}")

    window.manipulate_cb(None, "Expand", nodes["left"])
    if any(node.hide for node in graph.nodes) or any(edge.hide for edge in graph.edges):
        raise RuntimeError("Expand did not restore the collapsed node and edge")


def check_zoom(window):
    """Verify that Zoom In increases the scale and Fit restores it."""
    # Measure the initial fit so the check works at any window size.
    widget = window.get_current_widget()
    window.on_zoom_fit(None)
    fitted_zoom = widget.zoom_ratio
    window.on_zoom_in(None)
    if not 0 < fitted_zoom < widget.zoom_ratio:
        raise RuntimeError(f"Zoom in did not increase the zoom ratio from {fitted_zoom}")

    window.on_zoom_fit(None)
    if not isclose(widget.zoom_ratio, fitted_zoom):
        raise RuntimeError(f"Fit to Window did not restore the zoom ratio to {fitted_zoom}")


def exercise_graph(window, path):
    """Check the graph, exercise the viewer actions, then reopen the saved DOT."""
    graph = window.get_current_graph()
    check_graph(graph, path)
    check_collapse_and_expand(window, graph)
    check_zoom(window)

    saved_path = path.with_name("saved.2D.dot")
    if not window.save_file(str(saved_path)):
        raise RuntimeError("Failed to save the graph as DOT")
    window.open_file(str(saved_path))
    check_graph(window.get_current_graph(), saved_path)


def check_command(command, graph_path):
    """Launch the installed command in this process to inspect its GTK window."""
    executable = shutil.which(command)
    if not executable:
        raise SystemExit(f"{command} is missing from PATH")

    opens_file_on_startup = command == "stat-view"
    failure = SystemExit(f"{command} exited before the graph checks completed")

    def check_when_ready():
        """Wait for the launcher to open a window, then test it on the GTK thread."""
        nonlocal failure

        # Wait for the launcher to configure GTK and load the viewer itself.
        viewer = sys.modules.get("STATview")
        if viewer is None:
            return True

        # Standalone stat-gui opens the connection dialog before creating a viewer.
        if command == "stat-gui" and viewer.window is None:
            gtk = viewer.gtk
            for dialog in gtk.Window.list_toplevels():
                if isinstance(dialog, gtk.Dialog) and dialog.get_mapped() and dialog.get_title() == "Remote Connect":
                    dialog.get_widget_for_response(gtk.ResponseType.NO).clicked()  # Use Viewer
                    break
            return True

        window = viewer.window
        if window is None or not window.get_mapped():
            return True

        try:
            if opens_file_on_startup:
                if getattr(window.get_current_graph(), "cur_filename", None) != str(graph_path):
                    return True  # stat-view can map the window before layout finishes.
            else:
                window.open_file(str(graph_path))

            exercise_graph(window, graph_path)
            failure = None
        except Exception as exc:
            failure = exc  # Report errors after leaving the GTK loop.

        viewer.gtk.main_quit()
        return False

    def timed_out():
        """Fail even if a modal dialog is running a nested GTK event loop."""
        print(f"{command} timed out testing {graph_path}", file=sys.stderr, flush=True)
        os._exit(1)

    GLib.timeout_add(100, check_when_ready)
    GLib.timeout_add_seconds(30, timed_out)

    sys.argv = [executable]
    if opens_file_on_startup:
        sys.argv.append(str(graph_path))

    try:
        runpy.run_path(executable, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise

    if failure is not None:
        raise failure
    print(f"PASS: {command} opened, collapsed, expanded, zoomed, saved, and reopened the graph")


def main():
    """Create a temporary graph and run the requested launcher."""
    command, = sys.argv[1:]
    with TemporaryDirectory(prefix="stat-gui-smoke-") as directory:
        graph_path = Path(directory).resolve() / "sample.2D.dot"
        graph_path.write_text(SAMPLE_DOT, encoding="utf-8")

        # Keep the viewer's layout and export scratch files in the temp directory.
        os.chdir(graph_path.parent)
        check_command(command, graph_path)


if __name__ == "__main__":
    main()
