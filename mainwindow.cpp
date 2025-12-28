#include "mainwindow.h"
#include "analysis.h"

#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QComboBox>
#include <QPushButton>
#include <QMessageBox>
#include <QStackedWidget>
#include <QMenuBar>
#include <QMenu>
#include <QAction>
#include <QTextEdit>
#include <QLabel>
#include <QGroupBox>
#include <fstream>
#include <QDebug>
#include <vector>
#include <algorithm>
#include <cmath>

#include <QtCharts/QChartView>
#include <QtCharts/QLineSeries>
#include <QtCharts/QSplineSeries>
#include <QtCharts/QScatterSeries>
#include <QtCharts/QValueAxis>
#include <QtCharts/QBarSeries>
#include <QtCharts/QBarCategoryAxis>
#include <QtCharts/QBarSet>
#include <QtCharts/QChart>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent), chart(nullptr)
{
    checkDirectories();
    setupUI();
    setMinimumSize(900, 700);
    setWindowTitle("Статистический анализ данных");
}

MainWindow::~MainWindow(){}

void MainWindow::checkDirectories()
{
    QDir inpDir("Inp");
    if (!inpDir.exists()) {
        inpDir.mkdir(".");
    }

    QDir outDir("Out");
    if (!outDir.exists()) {
        outDir.mkdir(".");
    }
}

void MainWindow::setupUI()
{
    // Центральный виджет - стек страниц
    stackedWidget = new QStackedWidget(this);
    setCentralWidget(stackedWidget);

    // Создаем страницы
    QWidget *lab1 = createLab1Page();
    QWidget *lab2 = createLab2Page();
    QWidget *lab3 = createLab3Page();

    stackedWidget->addWidget(lab1);
    stackedWidget->addWidget(lab2);
    stackedWidget->addWidget(lab3);

    // Создаем меню
    createMenu();

    // По умолчанию показываем первую лабу
    showLab1();
}

void MainWindow::createMenu()
{
    QMenuBar *menuBar = this->menuBar();
    QMenu *labMenu = menuBar->addMenu("Лабораторные работы");

    QAction *actLab1 = new QAction("1. MLE, MLS и Графики", this);
    connect(actLab1, &QAction::triggered, this, &MainWindow::showLab1);
    labMenu->addAction(actLab1);

    QAction *actLab2 = new QAction("2. Критерии (Граббс, Фишер, Стьюдент)", this);
    connect(actLab2, &QAction::triggered, this, &MainWindow::showLab2);
    labMenu->addAction(actLab2);

    QAction *actLab3 = new QAction("3. ANOVA, Шапиро, Вилкоксон", this);
    connect(actLab3, &QAction::triggered, this, &MainWindow::showLab3);
    labMenu->addAction(actLab3);
}

// --- СТРАНИЦА 1: Анализ (Графики) ---
QWidget* MainWindow::createLab1Page()
{
    QWidget *page = new QWidget();
    QVBoxLayout *layout = new QVBoxLayout(page);

    // Панель управления
    QGroupBox *controlsGroup = new QGroupBox("Управление анализом");
    QHBoxLayout *controlsLayout = new QHBoxLayout(controlsGroup);

    methodSelector = new QComboBox(this);
    methodSelector->addItem("MLE (Normal)", "MLE_Normal");
    methodSelector->addItem("MLE (Weibull)", "MLE_Weibull");
    methodSelector->addItem("MLS (Normal)", "MLS_Normal");
    methodSelector->addItem("MLS (Weibull)", "MLS_Weibull");

    QPushButton *btnGenerate = new QPushButton("Сгенерировать данные", this);
    connect(btnGenerate, &QPushButton::clicked, this, &MainWindow::onGenerateData);

    QPushButton *btnRun = new QPushButton("Построить график", this);
    connect(btnRun, &QPushButton::clicked, this, &MainWindow::onRunAnalysis);

    controlsLayout->addWidget(new QLabel("Метод:"));
    controlsLayout->addWidget(methodSelector, 1);
    controlsLayout->addWidget(btnGenerate);
    controlsLayout->addWidget(btnRun);

    layout->addWidget(controlsGroup);

    // График
    chart = new QChart();
    chartView = new QChartView(chart);
    chartView->setRenderHint(QPainter::Antialiasing);
    layout->addWidget(chartView, 1);

    return page;
}

// --- СТРАНИЦА 2: Тесты ---
QWidget* MainWindow::createLab2Page()
{
    QWidget *page = new QWidget();
    QVBoxLayout *layout = new QVBoxLayout(page);

    QLabel *header = new QLabel("<h2>Статистические критерии</h2>");
    header->setAlignment(Qt::AlignCenter);
    layout->addWidget(header);

    QPushButton *btnTest = new QPushButton("Запустить тесты (Граббс, Фишер, Стьюдент)", this);
    btnTest->setStyleSheet("padding: 10px; font-size: 14px;");
    connect(btnTest, &QPushButton::clicked, this, &MainWindow::onRunTests);
    layout->addWidget(btnTest);

    testsOutput = new QTextEdit(this);
    testsOutput->setReadOnly(true);
    testsOutput->setPlaceholderText("Нажмите кнопку выше, чтобы увидеть результаты тестов...");
    testsOutput->setFont(QFont("Courier New", 10)); // Моноширинный шрифт для красивых таблиц
    layout->addWidget(testsOutput, 1);

    return page;
}

QWidget* MainWindow::createLab3Page()
{
    QWidget *page = new QWidget();
    QVBoxLayout *layout = new QVBoxLayout(page);

    // Панель управления
    QGroupBox *controlsGroup = new QGroupBox("Управление анализом");
    QHBoxLayout *controlsLayout = new QHBoxLayout(controlsGroup);

    lab3MethodSelector = new QComboBox(this);
    lab3MethodSelector->addItem("ANOVA (однофакторный)", "ANOVA");
    lab3MethodSelector->addItem("Шапиро-Уилк (нормальность)", "Shapiro");
    lab3MethodSelector->addItem("Уилкоксон (ранговый)", "Wilcoxon");

    QPushButton *btnGenerate = new QPushButton("Сгенерировать данные", this);
    connect(btnGenerate, &QPushButton::clicked, this, &MainWindow::onGenerateDataLab3);

    QPushButton *btnRun = new QPushButton("Запустить анализ", this);
    connect(btnRun, &QPushButton::clicked, this, &MainWindow::onRunAnalysisLab3);

    // Кнопка графика
    QPushButton *btnChart = new QPushButton("Показать график Шапиро", this);
    btnChart->setEnabled(false);
    connect(btnChart, &QPushButton::clicked, this, &MainWindow::onShowShapiroChart);
    shapiroChartButton = btnChart;

    controlsLayout->addWidget(new QLabel("Тест:"));
    controlsLayout->addWidget(lab3MethodSelector, 1);
    controlsLayout->addWidget(btnGenerate);
    controlsLayout->addWidget(btnRun);
    controlsLayout->addWidget(btnChart);

    layout->addWidget(controlsGroup);

    // === НОВОЕ: УВЕЛИЧЕННАЯ ОБЛАСТЬ ГРАФИКА ===
    shapiroChart = new QChart();
    shapiroChartView = new QChartView(shapiroChart);
    shapiroChartView->setRenderHint(QPainter::Antialiasing);

    shapiroChartView->setMinimumHeight(400);
    shapiroChartView->setMinimumWidth(800);

    shapiroChartView->setVisible(false);
    layout->addWidget(shapiroChartView);

    // Поле вывода
    lab3Output = new QTextEdit(this);
    lab3Output->setReadOnly(true);
    lab3Output->setFont(QFont("Courier New", 10));
    layout->addWidget(lab3Output, 1);

    return page;
}

void MainWindow::onShowShapiroChart() {
    if (!shapiroChart || shapiroVisData.sample_data.empty()) {
        QMessageBox::warning(this, "Внимание", "Нет данных для визуализации");
        return;
    }

    // Очищаем старый график
    shapiroChart->removeAllSeries();
    // Удаляем оси правильно (сначала отсоединяем, потом удаляем)
    auto axes = shapiroChart->axes();
    for (auto axis : axes) {
        shapiroChart->removeAxis(axis);
        delete axis;
    }

    // === 1. ПОДГОТОВКА ДАННЫХ ДЛЯ ГИСТОГРАММЫ ===
    int bins = 12; // Количество столбцов
    if (shapiroVisData.sample_data.size() < 20) bins = 7; // Меньше столбцов для малых выборок

    double x_min = *std::min_element(shapiroVisData.sample_data.begin(), shapiroVisData.sample_data.end());
    double x_max = *std::max_element(shapiroVisData.sample_data.begin(), shapiroVisData.sample_data.end());

    // Добавляем небольшой отступ, чтобы точки на границе попадали внутрь
    double range = x_max - x_min;
    if (range < 1e-6) range = 1.0;

    // Чуть расширяем границы для красивого отображения
    x_min -= range * 0.05;
    x_max += range * 0.05;
    range = x_max - x_min;

    double bin_width = range / bins;

    // Подсчет частот
    std::vector<int> bin_counts(bins, 0);
    for (double x : shapiroVisData.sample_data) {
        int bin = static_cast<int>((x - x_min) / bin_width);
        if (bin >= bins) bin = bins - 1;
        if (bin < 0) bin = 0;
        bin_counts[bin]++;
    }

    // === 2. СОЗДАНИЕ ГИСТОГРАММЫ (Bar Series) ===
    QBarSeries *histSeries = new QBarSeries();
    histSeries->setName("Эмпирические данные");

    QBarSet *barSet = new QBarSet("Частота");
    barSet->setColor(QColor(100, 149, 237, 180)); // Cornflower Blue, полупрозрачный
    barSet->setBorderColor(Qt::black);

    double max_freq = 0;
    for (int count : bin_counts) {
        *barSet << count;
        if (count > max_freq) max_freq = count;
    }
    histSeries->append(barSet);
    shapiroChart->addSeries(histSeries);

    // === 3. СОЗДАНИЕ НОРМАЛЬНОЙ КРИВОЙ (Line/Spline Series) ===
    // Важно: QBarSeries использует категориальную ось X, где каждый столбец имеет координату индекса (0, 1, 2...)
    // Нам нужно преобразовать координаты X кривой Гаусса в координаты индексов столбцов.
    // Формула преобразования: x_index = (x_real - x_min) / bin_width - 0.5
    // (-0.5 потому что столбец 0 центрирован на 0, а начинается от -0.5)

    QSplineSeries *normalSeries = new QSplineSeries();
    normalSeries->setName("Теоретическое распределение");
    QPen pen(Qt::red);
    pen.setWidth(3);
    normalSeries->setPen(pen);

    double max_curve_y = 0;
    for (size_t i = 0; i < shapiroVisData.x_values.size(); ++i) {
        double x_real = shapiroVisData.x_values[i];
        double y_pdf = shapiroVisData.y_values[i];

        // 1. Преобразуем X в систему координат столбцов
        double x_mapped = (x_real - x_min) / bin_width - 0.5;

        // 2. Масштабируем Y (плотность) в частоту (количество штук)
        // Частота = Плотность * Общее_число * Ширина_интервала
        double y_mapped = y_pdf * shapiroVisData.sample_data.size() * bin_width;

        normalSeries->append(x_mapped, y_mapped);
        if (y_mapped > max_curve_y) max_curve_y = y_mapped;
    }
    shapiroChart->addSeries(normalSeries);

    // === 4. НАСТРОЙКА ОСЕЙ ===

    // Ось X (Категории)
    QBarCategoryAxis *axisX = new QBarCategoryAxis();
    QStringList categories;
    for (int i = 0; i < bins; ++i) {
        double bin_center = x_min + (i + 0.5) * bin_width;
        categories << QString::number(bin_center, 'f', 1);
    }
    axisX->setCategories(categories);
    axisX->setTitleText("Значения (центры интервалов)");
    shapiroChart->addAxis(axisX, Qt::AlignBottom);
    histSeries->attachAxis(axisX);
    normalSeries->attachAxis(axisX); // Привязываем кривую к тем же категориям!

    // Ось Y (Количество) - общая для обоих!
    QValueAxis *axisY = new QValueAxis();
    axisY->setTitleText("Количество (Частота)");
    // Устанавливаем максимум с запасом, учитывая и столбцы, и кривую
    double global_max = std::max(max_freq, max_curve_y);
    axisY->setRange(0, global_max * 1.15);

    // Делаем метки целыми числами, если макс значение небольшое
    if (global_max < 10) axisY->setLabelFormat("%.0f");

    shapiroChart->addAxis(axisY, Qt::AlignLeft);
    histSeries->attachAxis(axisY);
    normalSeries->attachAxis(axisY);

    // === 5. ИТОГОВОЕ ОФОРМЛЕНИЕ ===
    QString title = QString("Проверка нормальности (W=%1, p=%2)")
                    .arg(shapiroVisData.W, 0, 'f', 4)
                    .arg(shapiroVisData.p_value, 0, 'f', 4);
    shapiroChart->setTitle(title);
    shapiroChart->legend()->setVisible(true);
    shapiroChart->legend()->setAlignment(Qt::AlignBottom);

    shapiroChartView->setVisible(true);
}

void MainWindow::onGenerateDataLab3()
{
    QString methodId = lab3MethodSelector->currentData().toString();
    try {
        generateLab3InputData(methodId.toStdString());
        QMessageBox::information(this, "Успех", "Данные сгенерированы в папку Inp/" + methodId + "_inp.txt");
    } catch (const std::exception& e) {
        QMessageBox::critical(this, "Ошибка генерации", e.what());
    }
}

void MainWindow::onRunAnalysisLab3()
{
    int index = lab3MethodSelector->currentIndex();
    QString methodId = lab3MethodSelector->currentData().toString();

    if (shapiroChartButton) {
        shapiroChartButton->setEnabled(false);
    }

    std::string outFile = runLab3Analysis(index);
    if (outFile == "Error") {
        QMessageBox::critical(this, "Ошибка", "Не удалось выполнить расчет.");
        return;
    }

    // Читаем результат
    std::string result = formatLab3Output(outFile);
    QString qResult = QString::fromStdString(result);
    lab3Output->setText(qResult);

    // Парсинг для Шапиро
    if (methodId == "Shapiro") {
        double W = 0.0;
        double p = 0.0;
        bool foundW = false;
        bool foundP = false;

        QStringList lines = qResult.split('\n');
        for (const QString& line : lines) {
            if (line.contains("W-статистика:")) {
                QString value = line.split(':').last().trimmed();
                W = value.toDouble();
                foundW = true;
            }
            else if (line.contains("p-значение:")) {
                QString value = line.split(':').last().trimmed();
                p = value.toDouble();
                foundP = true;
            }
            if (foundW && foundP) break;
        }

        if (foundW && foundP) {
            std::ifstream inp("Inp/Shapiro_inp.txt");
            std::vector<double> data;
            if (inp.is_open()) {
                std::string line;
                bool dataSection = false;
                while (std::getline(inp, line)) {
                    if (line == "Data") { dataSection = true; continue; }
                    if (dataSection && !line.empty()) {
                        std::stringstream ss(line);
                        double val;
                        while (ss >> val) data.push_back(val);
                    }
                }
                inp.close();
            }

            if (!data.empty()) {
                shapiroVisData = prepareShapiroVisualizationData(data, W, p);
                if (shapiroChartButton) shapiroChartButton->setEnabled(true);
                onShowShapiroChart();
            }
        }
    } else {
        if (shapiroChartView) shapiroChartView->setVisible(false);
    }
}


// --- СЛОТЫ ПЕРЕКЛЮЧЕНИЯ ---
void MainWindow::showLab1() { stackedWidget->setCurrentIndex(0); }
void MainWindow::showLab2() { stackedWidget->setCurrentIndex(1); }
void MainWindow::showLab3() { stackedWidget->setCurrentIndex(2); }


// --- ЛОГИКА ЛАБ 1 ---
void MainWindow::onGenerateData()
{
    QString methodId = methodSelector->currentData().toString();
    try {
        generateInputData(methodId.toStdString());
        QMessageBox::information(this, "Успех", "Данные сгенерированы в папку Inp!");
        // Автоматически обновляем график после генерации
        onRunAnalysis();
    } catch (const std::exception& e) {
        QMessageBox::critical(this, "Ошибка генерации", e.what());
    }
}

void MainWindow::onRunAnalysis()
{
    int index = methodSelector->currentIndex();
    std::string xoutFile = runAnalysis(index);

    if (xoutFile == "Error") {
        QMessageBox::critical(this, "Ошибка", "Не удалось выполнить расчет. Проверьте входные данные.");
    } else {
        loadPlotData(xoutFile);
    }
}

void MainWindow::loadPlotData(const std::string& xoutFile)
{
    std::ifstream file(xoutFile);
    if (!file.is_open()) return;

    chart->removeAllSeries();
    if (chart->axisX()) chart->removeAxis(chart->axisX());
    if (chart->axisY()) chart->removeAxis(chart->axisY());

    int numSeries;
    file >> numSeries;

    std::vector<int> seriesPoints(numSeries);
    for (int i = 0; i < numSeries; ++i) file >> seriesPoints[i];

    std::vector<std::vector<double>> xData(numSeries), yData(numSeries);
    for (int i = 0; i < numSeries; ++i) {
        xData[i].resize(seriesPoints[i]);
        for (int j = 0; j < seriesPoints[i]; ++j) file >> xData[i][j];
    }
    for (int i = 0; i < numSeries; ++i) {
        yData[i].resize(seriesPoints[i]);
        for (int j = 0; j < seriesPoints[i]; ++j) file >> yData[i][j];
    }
    file.close();

    std::vector<std::string> seriesNames = {"Данные (K-M)", "Нижн. граница", "Модель", "Верх. граница"};
    QValueAxis *axisX = new QValueAxis; axisX->setTitleText("X / ln(X)");
    QValueAxis *axisY = new QValueAxis; axisY->setTitleText("Zp / Yp");

    chart->addAxis(axisX, Qt::AlignBottom);
    chart->addAxis(axisY, Qt::AlignLeft);

    for (int i = 0; i < numSeries; ++i) {
        if (i == 0) {
            QScatterSeries *s = new QScatterSeries();
            s->setName(QString::fromStdString(seriesNames[i]));
            s->setMarkerSize(7);
            for(int j=0; j<seriesPoints[i]; ++j) s->append(xData[i][j], yData[i][j]);
            chart->addSeries(s);
            s->attachAxis(axisX); s->attachAxis(axisY);
        } else {
            QLineSeries *s = new QLineSeries();
            s->setName(QString::fromStdString(seriesNames[i]));
            if(i==1 || i==3) s->setPen(QPen(s->color(), 2, Qt::DashLine));
            else s->setPen(QPen(s->color(), 3));
            for(int j=0; j<seriesPoints[i]; ++j) s->append(xData[i][j], yData[i][j]);
            chart->addSeries(s);
            s->attachAxis(axisX); s->attachAxis(axisY);
        }
    }
    chart->setTitle("Анализ: " + methodSelector->currentText());
}

// --- ЛОГИКА ЛАБ 2 ---
void MainWindow::onRunTests()
{
    try {
        std::string result = runStatisticalTestsDemo();
        // Вместо MessageBox выводим в текстовое поле на той же странице
        testsOutput->setText(QString::fromStdString(result));
    } catch (const std::exception& e) {
        testsOutput->setText("Ошибка выполнения тестов: " + QString(e.what()));
    }
}

void MainWindow::onRunLab3()
{
    try {
        std::string result = runStatisticalTestsLab3();
        lab3Output->setText(QString::fromStdString(result));
    } catch (const std::exception& e) {
        lab3Output->setText("Ошибка: " + QString(e.what()));
    }
}