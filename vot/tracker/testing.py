"""Runs a tracker on a sequence to check its integration (the ``vot test`` command)."""

from typing import TYPE_CHECKING, Any

import matplotlib.pylab as plt
from matplotlib import get_backend

from vot import get_logger
from vot.dataset import Sequence, load_sequence, Frame
from vot.dataset.dummy import generate_dummy
from vot.dataset.proxy import ObjectsHideFilterSequence
from vot.experiment.helpers import MultiObjectHelper
from vot.region import Region
from vot.tracker import ObjectStatus, TrackerRuntime, TrackerException, ObjectQuery, \
    OnlineTrackerRuntime, FrameObjects
from vot.utilities import normalize_path
from vot.utilities.draw import MatplotlibDrawHandle

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import KeyEvent


def run_tracker_test(runtime: TrackerRuntime, visualize: bool = False, sequence: str | None = None, ignore: list[str] | None = None) -> None:
    """Run a test for a tracker."""

    logger = get_logger()

    handle: MatplotlibDrawHandle | None = None
    figure = None
    axes = None

    def visualize_state(axes: "Axes", frame: Frame, reference: list[Region | None], state: FrameObjects) -> None:
        """Visualize the frame and the state of the tracker."""
        assert handle is not None, "visualize_state() called without an initialised draw handle"
        axes.clear()
        image = frame.image()
        assert image is not None, "frame.image() returned None"
        handle.image(image)
        if not isinstance(state, list):
            state = [state]
        for gt, st in zip(reference, state):
            if gt is not None:
                handle.style(color="green").region(gt)
            handle.style(color="red").region(st.region)

    try:

        # ``sequence`` may be a path or None; resolve it to a ``Sequence``.
        seq: Sequence
        if sequence is None:
            logger.info("Generating dummy sequence")
            seq = generate_dummy(50, objects=3 if runtime.multiobject else 1)
        else:
            logger.info(f"Loading sequence from {sequence}")
            seq = load_sequence(normalize_path(sequence))

        if ignore:
            seq = ObjectsHideFilterSequence(seq, set(ignore))

        context: dict[str, Any] = {"continue": True}

        def on_press(event: "KeyEvent") -> None:
            """Callback for key press event."""
            if event.key == 'q':
                context["continue"] = False

        if visualize:
            logger.info("Visualizing sequence")

            figure = plt.figure()
            canvas = figure.canvas
            # ``set_window_title`` only exists on some matplotlib backends.
            set_title = getattr(canvas, "set_window_title", None)
            if callable(set_title):
                set_title('VOT Test')
            axes = figure.add_subplot(1, 1, 1)
            axes.set_aspect("equal")
            handle = MatplotlibDrawHandle(axes, size=seq.size)
            context["click"] = canvas.mpl_connect('key_press_event', on_press)
            handle.style(fill=False)
            backend = str(get_backend()).lower()
            non_interactive_backends = {
                "agg",
                "cairo",
                "pdf",
                "pgf",
                "ps",
                "svg",
                "template",
                "module://matplotlib_inline.backend_inline",
                "module://ipykernel.pylab.backend_inline",
            }
            if backend in non_interactive_backends:
                logger.warning("Visualization requested, but backend '%s' is non-interactive. "
                               "Use a GUI backend (QtAgg/TkAgg) to show a window.", get_backend())
            else:
                plt.ion()
                figure.show()
                plt.pause(0.001)

        helper = MultiObjectHelper(seq)

        if isinstance(runtime, OnlineTrackerRuntime):

            logger.info("Initializing tracker")

            frame = seq.frame(0)
            state, _ = runtime.initialize(frame, [ObjectStatus(r, {}) for x in helper.new(0) if (r := frame.object(x)) is not None])

            if visualize:
                assert axes is not None and figure is not None
                visualize_state(axes, frame, [frame.object(x) for x in helper.objects(0)], state)
                figure.canvas.draw()
                figure.canvas.flush_events()
                plt.pause(0.001)

            for i in range(1, len(seq)):

                logger.info(f"Processing frame {i}/{len(seq)-1}")
                frame = seq.frame(i)
                state, _ = runtime.update(frame, [ObjectStatus(r, {}) for x in helper.new(i) if (r := frame.object(x)) is not None])

                if visualize:
                    assert axes is not None and figure is not None
                    visualize_state(axes, frame, [frame.object(x) for x in helper.objects(i)], state)
                    figure.canvas.draw()
                    figure.canvas.flush_events()
                    plt.pause(0.001)

                if not context["continue"]:
                    break

            logger.info("Stopping tracker")

            runtime.stop()

            logger.info("Test concluded successfully")


        else:

            # Run tracker in batch mode

            queries: list[ObjectQuery] = []
            for i in range(len(seq)):
                frame = seq.frame(i)
                queries.extend([ObjectQuery(r, {}, i) for x in helper.new(i) if (r := frame.object(x)) is not None])

            status = runtime.run(seq, queries=queries)

            # Visualize results offline if requested
            if visualize:
                logger.info("Visualizing results")
                for i in range(len(seq)):
                    assert axes is not None and figure is not None
                    frame = seq.frame(i)
                    state = [obj[i] for obj in status.objects]
                    visualize_state(axes, frame, [frame.object(x) for x in helper.objects(i)], state)
                    figure.canvas.draw()
                    figure.canvas.flush_events()
                    plt.pause(0.001)
                    if not context["continue"]:
                        break

    except TrackerException as te:
        logger.error(f"Error during tracker execution: {te}")
    except KeyboardInterrupt:
        pass
    finally:
        # After any error: a tracker process left running keeps the command from exiting.
        if runtime:
            runtime.stop()
