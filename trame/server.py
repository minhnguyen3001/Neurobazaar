from trame.app import get_server
from trame.decorators import TrameApp, change, trigger
from trame.widgets import vtk
import numpy as np
import vtk as standard_vtk
import pandas as pd
from io import BytesIO
import base64

@TrameApp()
class HistogramApp:
    """
    This class uses VTK to render and visualize a histogram.
    It is interactive and allows the user to change the number of bins,
    upload a CSV file, and select a column.
    By default, the number of bins is set to 5.
    """
    
    def __init__(self):
        # Initialize server
        self.server = get_server(client_type="vue2")

        # Initialize data and states
        self.np_data = np.random.normal(size=1000)
        self.server.state.bins = 5
        self.df = None
        self.server.state.selected_column = None
        self.server.state.error_message = ""

        # Initialize VTK objects
        self.histogram_vtk()
        self.client_view = vtk.VtkRemoteView(
            self.renderWindow, trame_server=self.server, ref="view"
        )

    def histogram_vtk(self):
        """
        Setup VTK histogram visualization. on_bins_change fills it when the server starts.
        """
        # Create vtkTable and vtkFloatArray(s)
        self.table = standard_vtk.vtkTable()
        self.arrX = standard_vtk.vtkFloatArray()
        self.arrX.SetName("X Axis")
        self.arrY = standard_vtk.vtkFloatArray()
        self.arrY.SetName("Frequency")

        # Add vtkFloatArray(s) to vtkTable
        self.table.AddColumn(self.arrX)
        self.table.AddColumn(self.arrY)

        # Create and setup vtkPlotBar
        self.plot = standard_vtk.vtkPlotBar()
        self.plot.SetInputData(self.table)
        self.plot.SetInputArray(0, "X Axis")
        self.plot.SetInputArray(1, "Frequency")
        self.plot.SetColor(0, 0, 0, 255)

        # Create vtkChartXY and add plot
        self.chart = standard_vtk.vtkChartXY()
        self.chart.SetBarWidthFraction(1.0)
        self.chart.GetAxis(0).SetTitle("Frequency")
        self.chart.GetAxis(1).SetTitle("Feature")
        self.chart.AddPlot(self.plot)

        # Create vtkContextView and add chart
        self.view = standard_vtk.vtkContextView()
        self.view.GetScene().AddItem(self.chart)
        self.renderWindow = self.view.GetRenderWindow()
        self.view.GetRenderWindow().SetSize(800, 600)

    def update_histogram(self, bins):
        """
        Update the histogram when the bins or the data change.
        """
        try:
            self.hist, self.bin_edges = np.histogram(self.np_data, bins=int(bins))
        except (TypeError, ValueError):  # Text, or a missing or infinite value
            self.server.state.error_message = (
                f'Column "{self.server.state.selected_column}" cannot be drawn: it needs numbers only, '
                "with no missing or infinite values. The chart was not changed."
            )
            return
        self.server.state.error_message = ""

        if len(self.hist) == 1:  # VTK draws a lone bar 0.1 wide, so draw it as two touching halves
            self.hist = np.repeat(self.hist, 2)
            self.bin_edges = np.linspace(*self.bin_edges, 3)

        self.arrX.Reset()
        self.arrY.Reset()

        for i in range(len(self.hist)):
            # vtkPlotBar centres each bar on its X value
            self.arrX.InsertNextValue((self.bin_edges[i] + self.bin_edges[i + 1]) / 2)
            self.arrY.InsertNextValue(self.hist[i])

        # The chart caches each array's range: without these the axes keep fitting the previous data
        self.arrX.Modified()
        self.arrY.Modified()
        self.table.Modified()
        self.chart.RecalculateBounds()
        self.client_view.update()  # Renders and pushes the new image to the browser

    @change("bins")
    def on_bins_change(self, bins, **kwargs):
        """
        Handler for bin changes.
        """
        self.update_histogram(bins)
        print("Changed bins to:", bins)

    @trigger("load_file")
    def load_file(self, content):
        """
        Load a base64-encoded CSV file sent by the browser.
        A trigger, not a state variable: trame sends state changes to every connected browser.
        """
        try:
            df = pd.read_csv(BytesIO(base64.b64decode(content)))
        except ValueError:  # Includes pandas' parser errors and undecodable bytes
            self.server.state.error_message = "This file could not be read as CSV. The chart was not changed."
            return
        if df.empty:
            self.server.state.error_message = "This file has no data rows. The chart was not changed."
            return

        self.df = df
        self.server.state.column_options = df.columns.tolist()
        # Select the first column by default, and redraw even if the previous file's column had the same name
        self.server.state.selected_column = self.server.state.column_options[0]
        self.server.state.dirty("selected_column")

    @change("selected_column")
    def on_selected_column_change(self, selected_column, **kwargs):
        """
        Handler for selected column changes.
        """
        if self.df is not None and selected_column in self.df:
            self.np_data = self.df[selected_column].values
            self.update_histogram(self.server.state.bins)

if __name__ == "__main__":
    histogram_app = HistogramApp()
    histogram_app.server.start()
