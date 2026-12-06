======
Guides
======

Each guide does one task with your own data, from start to finish. The notebooks among them are not executed when the
docs are built (they need your own data, a GPU or many minutes of CPU); some are stored with the outputs of a run. Run
them yourself and change the parameters in their first cell. They call the command line's own stages, so the files they
write are the command line's, with the same provenance (``python -m anri.<module> show <file>``).

- :doc:`rendering_parameters`: run the stages of ``python -m anri.simulate`` on a map, with a plot for each option, and
  write an ImageD11 dataset; it prints the command line that does the same.
- :doc:`indexing_parameters`: run the stages of ``python -m anri.index`` on an ImageD11 dataset, with a diagnostic
  plot and, where it is cheap, a slider for each option.
- :doc:`calibration`: run ``python -m anri.calib fit`` on an indexed map and the scan's peaks, with plots to choose
  its options before the fit and to judge the geometry after it (residuals, and the strain it leaves), and write
  ImageD11 parameter files.
- :doc:`compare_frames`: compare a measured dataset's frames, row by row and frame by frame, with a map's forward
  model (``python -m anri.simulate prepare --scan-dataset``).
- :doc:`powder`: sum a dataset's pixels into a powder pattern, for phase identification and for refining a cell with a
  Rietveld or Le Bail program.

Figures that survive a restart
------------------------------

The notebooks draw with ipympl (``%matplotlib widget``) when ``interactive = True``, their default: each figure can be
zoomed and panned, and sliders redraw it. A widget lives in the Jupyter server, so after a restart of the server (or of
the machine) a saved notebook shows "Error displaying widget: model not found" where each figure was. To keep the
figures, turn on JupyterLab's widget state saving once: *Settings* → *Settings Editor* → *Jupyter Widgets* → *Save
Widget State Automatically*, or in ``~/.jupyter/lab/user-settings/@jupyter-widgets/jupyterlab-manager/
plugin.jupyterlab-settings``:

.. code-block:: json

    {"saveState": true}

Each save then stores every figure as it was last drawn, zoom included (about 40 kB each), and after a restart it is
shown as a picture, with the sliders at their last values; run the notebook again to interact. The same setting keeps
the figures of ImageD11's notebooks.

``interactive = False`` draws each figure once, at the parameters' values, as an inline image, with no widgets at all:
the stored runs in these docs are made that way, so that they show as pictures and hold no widget state.

.. toctree::
    :hidden:

    rendering_parameters
    indexing_parameters
    calibration
    compare_frames
    powder
