#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shack-Hartmann wavefront sensor : camera (camera.py) + wavefront widget
(hartmannWavefront.py). Only the camera window opens at start; the wavefront
window is opened with the 'Wavefront' button.

@author: juliengautier
"""
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QDockWidget, QPushButton
from PyQt6.QtCore import Qt
from camera import CAMERA
from hartmannWavefront import WAVEFRONT
import sys
import shutil
import pathlib
import qdarkstyle


class HARTMANN(QWidget):

    def __init__(self, cam='Hartmann', confFile='confCamera.ini', **kwds):
        super(HARTMANN, self).__init__()
        here = pathlib.Path(__file__).parent
        if not (here / confFile).exists() and (here / 'confCamera-SOURCE.ini').exists():
            shutil.copy(here / 'confCamera-SOURCE.ini', here / confFile)  # first start
        self.CAM = CAMERA(cam=cam, confFile=confFile, **kwds)
        self.setWindowTitle(self.CAM.windowTitle())
        self.setWindowIcon(self.CAM.windowIcon())
        self.WF = WAVEFRONT(CAM=self.CAM, parent=self, name=cam)

        self.wfButton = QPushButton('Wavefront')
        self.wfButton.setMinimumHeight(30)
        self.wfButton.clicked.connect(self.openWavefront)
        dock = QDockWidget(self)
        dock.setTitleBarWidget(QWidget())
        dock.setWidget(self.wfButton)
        self.CAM.visualisation.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, dock)
        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(self.CAM)

    def openWavefront(self):
        '''open the wavefront window, or bring it to the front if already open'''
        if self.WF.isMinimized():
            self.WF.showNormal()
        else:
            self.WF.show()
        self.WF.raise_()
        self.WF.activateWindow()

    def closeEvent(self, event):
        if self.WF.isWinOpen:
            self.WF.close()
        self.CAM.closeEvent(event)
        event.accept()


if __name__ == "__main__":
    appli = QApplication(sys.argv)
    appli.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
    e = HARTMANN(cam='Hartmann', scan=False, motRSAI=False)
    e.show()
    sys.exit(appli.exec())
