#ifndef ANALYSIS_H
#define ANALYSIS_H

#include <string>
#include <vector>
#include <functional>
#include <limits>
#include <map>

struct OptData {
    int n;
    std::vector<double> x;
    std::vector<int> r;
};
extern OptData globalOptData;



std::string runAnalysis(int methodIndex);

void generateInputData(const std::string& methodId);


std::string runStatisticalTestsDemo();


void run_MLE_Normal(std::string ff);

void run_MLE_Weibull(std::string ff);

void run_MLS(std::string ff, int ku);


double norm_cdf(double x);
double norm_ppf(double p);
double norm_pdf(double x);
double t_ppf(double p, double f);

void cum(int n, double* x, int* r, int &k, double* fcum, double* ycum);

double NormalMinFunction(std::vector<double> xsimpl);
double WeibullMinFunction(std::vector<double> xsimpl);

void CovMatrixMleN(int n, const std::vector<double>& x, const std::vector<int>& r, double a, double s, double **&v);
void CovMatrixMleW(int n, const std::vector<double>& x, const std::vector<int>& r, double c, double b, double **&v);

void ordern(int n, double pr, double ps, double& er, double& vrs);
void orderw(int n, double pr, double ps, double &er, double &vrs);

void MleastSquare_weight(int n, int k, double **x, double **y, double **v, double **&db, double **&b, double *&yr);

void standart(int n, double* x, double &cp, double &cko);

std::string runStatisticalTestsLab3();

std::string runOneWayANOVA(const std::vector<std::vector<double>>& groups, double alpha = 0.05);


std::string runShapiroWilkTest(const std::vector<double>& data, double alpha = 0.05);


std::string runWilcoxonRankSumTest(const std::vector<double>& sample1,
                                   const std::vector<double>& sample2,
                                   double alpha = 0.05);

double calculateCriticalFisher(int df1, int df2, double alpha);
double calculateShapiroWilkW(const std::vector<double>& data);
double calculateWilcoxonStatistic(const std::vector<double>& diff, const std::vector<double>& ranks);

void generateLab3InputData(const std::string& testId);


std::string runLab3Analysis(int testIndex);


std::string formatLab3Output(const std::string& filePath);

void runANOVAFromFile(const std::string& fileId);
void runShapiroFromFile(const std::string& fileId);
void runWilcoxonFromFile(const std::string& fileId);


static std::map<int, std::vector<double>> shapiroTable;
static bool shapiroTableLoaded = false;
struct ShapiroVisualizationData {
    std::vector<double> x_values;
    std::vector<double> y_values;
    std::vector<double> sample_data;
    double mean;
    double std;
    double W;
    double p_value;
};

ShapiroVisualizationData prepareShapiroVisualizationData(
    const std::vector<double>& data,
    double W,
    double p_value
);
#endif // ANALYSIS_H