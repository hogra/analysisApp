#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QDir>
#include "analysis.h"

QT_BEGIN_NAMESPACE
class QStackedWidget;
class QChartView;
class QChart;
class QComboBox;
class QPushButton;
class QVBoxLayout;
class QTextEdit;
class QGroupBox;
QT_END_NAMESPACE

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    void showLab1();
    void showLab2();
    void showLab3();

    void onRunAnalysis();
    void onGenerateData();

    void onRunTests();
    void onRunLab3();
    void onGenerateDataLab3();
    void onRunAnalysisLab3();
    void onShowShapiroChart();





private:
    void setupUI();
    void createMenu();
    void checkDirectories();


    QWidget* createLab1Page();
    QWidget* createLab2Page();
    QWidget* createLab3Page();

    void loadPlotData(const std::string& xoutFile);

    QStackedWidget *stackedWidget;

    QComboBox *methodSelector;
    QChartView *chartView;
    QChart *chart;

    QTextEdit *testsOutput;
    QTextEdit *lab3Output;
    QComboBox *lab3MethodSelector;

    QChartView *shapiroChartView;
    QChart *shapiroChart;
    bool shapiroChartInitialized;
    QPushButton *shapiroChartButton;



    ShapiroVisualizationData shapiroVisData;

};



#endif