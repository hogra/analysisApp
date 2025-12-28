#include "analysis.h"
#include "matrix.h"
#include "neldermead.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <sstream>
#include <map>


#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/distributions/fisher_f.hpp>

using namespace std;
using namespace boost::math;

OptData globalOptData;

double norm_cdf(double x) {
   boost::math::normal_distribution<>d(0, 1);
   return cdf(d, x);
}

double norm_ppf(double p) {
   if (p <= 0) p = 1e-15;
   if (p >= 1) p = 1.0 - 1e-15;
   boost::math::normal_distribution<>d(0, 1);
   return quantile(d, p);
}

double norm_pdf(double x) {
   boost::math::normal_distribution<>d(0, 1);
   return pdf(d, x);
}

double t_ppf(double p, double f) {
    if (p <= 0) p = 1e-15;
    if (p >= 1) p = 1.0 - 1e-15;
    if (f <= 0) f = 1.0;
    students_t_distribution<>d(f);
    return quantile(d, p);
}


void calcStats(const std::vector<double>& data, double& mean, double& var) {
    double sum = 0.0;
    for(double x : data) sum += x;
    mean = sum / data.size();

    double sq_sum = 0.0;
    for(double x : data) sq_sum += (x - mean) * (x - mean);
    var = sq_sum / (data.size() - 1);
}

std::string runStatisticalTestsDemo() {
    stringstream ss;
    ss << fixed << setprecision(4);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<> d1(10.0, 1.5);
    std::normal_distribution<> d2(11.5, 1.0);

    int n1 = 20, n2 = 25;
    vector<double> s1(n1), s2(n2);
    for(int i=0; i<n1; ++i) s1[i] = d1(gen);
    for(int i=0; i<n2; ++i) s2[i] = d2(gen);

    double m1, v1, m2, v2;
    calcStats(s1, m1, v1);
    calcStats(s2, m2, v2);

    ss << "Выборка 1: N=" << n1 << ", Mean=" << m1 << ", Var=" << v1 << "\n";
    ss << "Выборка 2: N=" << n2 << ", Mean=" << m2 << ", Var=" << v2 << "\n\n";

    ss << "КРИТЕРИЙ ФИШЕРА\n";
    double F = (v1 > v2) ? (v1 / v2) : (v2 / v1);
    double df1 = (v1 > v2) ? (n1 - 1) : (n2 - 1);
    double df2 = (v1 > v2) ? (n2 - 1) : (n1 - 1);

    boost::math::fisher_f_distribution<> f_dist(df1, df2);
    double p_val_fisher = 2.0 * (1.0 - cdf(f_dist, F));

    ss << "F=" << F << ", p=" << p_val_fisher << "\n";
    bool vars_equal = p_val_fisher > 0.05;
    ss << (vars_equal ? "Дисперсии равны\n\n" : "Дисперсии НЕ равны\n\n");

    ss << "КРИТЕРИЙ СТЬЮДЕНТА\n";
    double t_stat, df_t, p_val_t;

    if (vars_equal) {
        double sp = sqrt(((n1 - 1)*v1 + (n2 - 1)*v2) / (n1 + n2 - 2));
        t_stat = (m1 - m2) / (sp * sqrt(1.0/n1 + 1.0/n2));
        df_t = n1 + n2 - 2;
        ss << "(Равные дисперсии) ";
    } else {
        double se = sqrt(v1/n1 + v2/n2);
        t_stat = (m1 - m2) / se;
        double num = pow(v1/n1 + v2/n2, 2);
        double den = pow(v1/n1, 2)/(n1-1) + pow(v2/n2, 2)/(n2-1);
        df_t = num / den;
        ss << "(Неравные дисперсии) ";
    }

    students_t_distribution<> t_dist(df_t);
    p_val_t = 2.0 * (1.0 - cdf(t_dist, abs(t_stat)));

    ss << "t=" << t_stat << ", p=" << p_val_t << "\n";
    ss << (p_val_t > 0.05 ? "Средние равны\n\n" : "Средние НЕ равны\n\n");

    ss << "КРИТЕРИЙ ГРАББСА\n";
    s1.push_back(100.0); // Выброс
    n1++;
    calcStats(s1, m1, v1);

    double max_dev = 0, val_outlier = 0;
    for (double x : s1) {
        if (abs(x - m1) > max_dev) { max_dev = abs(x - m1); val_outlier = x; }
    }

    double G_calc = max_dev / sqrt(v1);
    double alpha = 0.05;
    double t_crit_grubbs = quantile(students_t_distribution<>(n1 - 2), 1.0 - alpha / (2.0 * n1));
    double G_crit = ((n1 - 1) / sqrt(n1)) * sqrt( (t_crit_grubbs*t_crit_grubbs) / (n1 - 2 + t_crit_grubbs*t_crit_grubbs) );

    ss << "Подозрит.: " << val_outlier << ", G=" << G_calc << ", G_crit=" << G_crit << "\n";
    ss << (G_calc > G_crit ? "Выброс обнаружен\n" : "Выбросов нет\n");

    return ss.str();
}


void generateNormalData(const std::string& filePath, bool isMLE)
{
    const int n = 20;
    const double mu = 5.0;
    const double sigma = 0.2;
    const double censorRate = 0.15;
    const int kp = 15;
    const double p[] = {0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995};

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<> dist(mu, sigma);
    std::uniform_real_distribution<> uniform(0.0, 1.0);

    std::vector<double> data(n);
    std::vector<int> r(n);

    for (int i = 0; i < n; ++i) {
        data[i] = dist(gen);
        r[i] = (uniform(gen) < censorRate) ? 1 : 0;
    }
    std::sort(data.begin(), data.end());

    std::ofstream out(filePath);
    if (!out.is_open()) throw std::runtime_error("Cannot write to file");

    out << std::fixed << std::setprecision(8);
    out << "Samples_size\n" << n << "\n";
    if (isMLE) { out << "beta\n0.95\neps_output\n1.e-15\n"; }
    out << "Data\n";
    for (int i = 0; i < n; ++i) out << data[i] << (i % 10 == 9 ? "\n" : " ");
    if (n % 10 != 0) out << "\n";
    out << "Censorizes\n";
    for (int i = 0; i < n; ++i) out << r[i] << (i % 10 == 9 ? "\n" : " ");
    if (n % 10 != 0) out << "\n";
    out << "kp\n" << kp << "\n";
    out << "P\n";
    for (int i = 0; i < kp; ++i) out << p[i] << " ";
    out << "\n";
    out.close();
}

void generateWeibullData(const std::string& filePath, bool isMLE)
{
    const int n = 20;
    const double c = 10000.0;
    const double b = 2.0;
    const double censorRate = 0.15;
    const int kp = 22;
    const double p[] = {0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325, 0.375, 0.425, 0.475, 0.525,
                        0.575, 0.625, 0.675, 0.725, 0.775, 0.825, 0.875, 0.925, 0.975, 0.99, 0.995};

    std::random_device rd;
    std::mt19937 gen(rd());
    std::weibull_distribution<> dist(b, c);
    std::uniform_real_distribution<> uniform(0.0, 1.0);

    std::vector<double> data(n);
    std::vector<int> r(n);

    for (int i = 0; i < n; ++i) {
        data[i] = dist(gen);
        // log(0) = -inf сломает график
        if (data[i] <= 1e-6) data[i] = 1e-6;
        r[i] = (uniform(gen) < censorRate) ? 1 : 0;
    }
    std::sort(data.begin(), data.end());

    std::ofstream out(filePath);
    if (!out.is_open()) throw std::runtime_error("Cannot write to file");

    out << std::fixed << std::setprecision(8);
    out << "Samples_size\n" << n << "\n";
    if (isMLE) { out << "beta\n0.95\neps_output\n1.e-15\n"; }
    out << "Data\n";
    for (int i = 0; i < n; ++i) out << data[i] << (i % 10 == 9 ? "\n" : " ");
    if (n % 10 != 0) out << "\n";
    out << "Censorizes\n";
    for (int i = 0; i < n; ++i) out << r[i] << (i % 10 == 9 ? "\n" : " ");
    if (n % 10 != 0) out << "\n";
    out << "kp\n" << kp << "\n";
    out << "P\n";
    for (int i = 0; i < kp; ++i) out << p[i] << " ";
    out << "\n";
    out.close();
}

void generateInputData(const std::string& methodId)
{
    std::string filePath = "Inp/" + methodId + "_inp.txt";
    if (methodId == "MLE_Normal") generateNormalData(filePath, true);
    else if (methodId == "MLS_Normal") generateNormalData(filePath, false);
    else if (methodId == "MLE_Weibull") generateWeibullData(filePath, true);
    else if (methodId == "MLS_Weibull") generateWeibullData(filePath, false);
}

std::string runAnalysis(int methodIndex)
{
    std::string fileId;
    std::string xoutFile;
    try {
        switch (methodIndex) {
            case 0: fileId = "MLE_Normal"; run_MLE_Normal(fileId); break;
            case 1: fileId = "MLE_Weibull"; run_MLE_Weibull(fileId); break;
            case 2: fileId = "MLS_Normal"; run_MLS(fileId, 0); break;
            case 3: fileId = "MLS_Weibull"; run_MLS(fileId, 1); break;
            default: return "Error";
        }
        xoutFile = "Out/" + fileId + ".xout";
        return xoutFile;
    } catch (...) {
        return "Error";
    }
}

void cum(int n, double* x, int* r, int &k, double* fcum, double* ycum) {
    int i, j;
    double s;
    k = 0;
    for (i = 1; i <= n; i++) {
        s = 1.0;
        for (j = 1; j <= i; j++)
            if (r[j - 1] == 0) s = s * (n * 1.0 - j * 1.0) / (n * 1.0 - j * 1.0 + 1.0);
        if (r[i - 1] == 0) {
            fcum[k] = (i - 0.3) / (n + 0.4);
            if (s==1 || s==0) fcum[k] = ((1-s)*n-0.375)/(n+0.25);
            ycum[k] = x[i - 1];
            k++;
        }
    }
}

void standart(int n, double* x, double &cp, double &cko)
{
  int i;
  cp=0;cko=0;
  for (i=0;i<n;i++) cp+=x[i];
  cp/=n;
  for (i=0;i<n;i++) cko+=pow(x[i]-cp,2);
  cko=sqrt(cko/(n-1));
}

void run_MLE_Normal(string ff) {
    int i, j, k, kx, icount, kp, nx;
    string s1;
    double **v, *fcum, *ycum, *xplow, *xpup, *zp, *p, *xp;
    double beta, eps, *xq, z, se, t_crit;
    int *rq;

    ifstream inp("Inp/" + ff + "_inp.txt");
    if (!inp.is_open()) throw std::runtime_error("Cannot open input file");
    inp >> s1 >> globalOptData.n >> s1 >> beta >> s1 >> eps >> s1;
    globalOptData.x.resize(globalOptData.n);
    for (i = 0; i < globalOptData.n; i++) { inp >> globalOptData.x[i]; }
    inp >> s1;
    globalOptData.r.resize(globalOptData.n);
    for (i = 0; i < globalOptData.n; i++) { inp >> globalOptData.r[i]; }
    inp >> s1 >> kp >> s1;
    p = new double[kp]; zp = new double[kp]; xp = new double[kp];
    for (i = 0; i < kp; i++) inp >> p[i];
    inp.close();

    nx = 2; v = createMatrix(nx, nx); vector<double> xsimpl;
    double cp = 0, cko = 0; k = 0;
    for (i = 0; i < globalOptData.n; i++) {
        k += (1 - globalOptData.r[i]);
        cp += (1 - globalOptData.r[i]) * globalOptData.x[i];
        cko += (1 - globalOptData.r[i]) * globalOptData.x[i] * globalOptData.x[i];
    }
    double cp_init = cp / k;
    double cko_init = sqrt((cko - cp_init * cp_init * k) / (k - 1));
    xsimpl.push_back(cp_init); xsimpl.push_back(cko_init);

    double q = 0; icount = 0;
    // Всегда запускаем оптимизацию, чтобы получить наиболее точные оценки MLE
    icount = neldermead(xsimpl, eps, NormalMinFunction);
    q = NormalMinFunction(xsimpl);

    CovMatrixMleN(globalOptData.n, globalOptData.x, globalOptData.r, xsimpl[0], xsimpl[1], v);

    xplow = new double[kp]; xpup = new double[kp];
    t_crit = t_ppf(1. - (1. - beta) / 2., k - 1);

    for (i = 0; i < kp; i++) {
        zp[i] = norm_ppf(p[i]);
        xp[i] = xsimpl[0] + zp[i] * xsimpl[1];
        se = sqrt(v[0][0] + pow(zp[i], 2) * v[1][1] + 2 * zp[i] * v[0][1]);
        xplow[i] = xp[i] - t_crit * se; xpup[i] = xp[i] + t_crit * se;
    }

    fcum = new double[globalOptData.n]; ycum = new double[globalOptData.n];
    xq = new double[globalOptData.n]; rq = new int[globalOptData.n];
    for (i = 0; i < globalOptData.n; i++) { xq[i] = globalOptData.x[i]; rq[i] = globalOptData.r[i]; }
    cum(globalOptData.n, xq, rq, k, fcum, ycum);

    vector<double> xx, y;
    int nc = 4; int m[] = {k, kp, kp, kp};
    for (i = 0; i < k; i++) { xx.push_back(ycum[i]); y.push_back(norm_ppf(fcum[i])); }
    for (i = 0; i < kp; i++) { xx.push_back(xplow[i]); y.push_back(zp[i]); }
    for (i = 0; i < kp; i++) { xx.push_back(xp[i]); y.push_back(zp[i]); }
    for (i = 0; i < kp; i++) { xx.push_back(xpup[i]); y.push_back(zp[i]); }

    ofstream out1("Out/" + ff + ".xout");
    out1 << nc << endl; for (i = 0; i < nc; i++) out1 << m[i] << " "; out1 << endl;
    int km = 0;
    for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << xx[j + km] << " "; km += m[i]; out1 << endl; }
    km = 0;
    for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << y[j + km] << " "; km += m[i]; out1 << endl; }
    out1.close();

    ofstream out("Out/" + ff + ".out");
    out << "Method:" << ff << "\n"; out << "n=" << globalOptData.n << "\nX\n";
    for (i = 0; i < globalOptData.n; i++) out << globalOptData.x[i] << " , ";
    out << "\nR\n";
    for (i = 0; i < globalOptData.n; i++) out << globalOptData.r[i] << " , ";
    out << "\ncp*=" << cp_init << "\ncko*=" << cko_init << "\nQ=" << q << "\nicount=" << icount << endl;
    out << "cp(mu)=" << xsimpl[0] << "\ncko(sigma)=" << xsimpl[1] << "\nP\n";
    for (i = 0; i < kp; i++) out << p[i] << " ; ";
    out << "\nXplow\n"; for (i = 0; i < kp; i++) out << xplow[i] << " ; ";
    out << "\nXp\n"; for (i = 0; i < kp; i++) out << xp[i] << " ; ";
    out << "\nXpup\n"; for (i = 0; i < kp; i++) out << xpup[i] << " ; ";
    out << "\nv11=" << v[0][0] << "\nv12=" << v[0][1] << "\nv21=" << v[1][0] << "\nv22=" << v[1][1] << "\n";
    out.close();

    delete[] fcum; delete[] ycum; delete[] xq; delete[] rq;
    delete[] xplow; delete[] xpup; delete[] zp; delete[] p; delete[] xp;
    clearMatrix(v, nx); globalOptData.x.clear(); globalOptData.r.clear();
}

void run_MLE_Weibull(string ff) {
    int i, j, k, kx, icount, kp, nx;
    string s1;
    double **v, *fcum, *ycum, *xplow, *xpup, *zp, *p, *xp;
    double beta, eps, *xq, z, se, t_crit;
    int *rq;

    ifstream inp("Inp/" + ff + "_inp.txt");
    if (!inp.is_open()) throw std::runtime_error("Cannot open input file");
    inp >> s1 >> globalOptData.n >> s1 >> beta >> s1 >> eps >> s1;
    globalOptData.x.resize(globalOptData.n);
    for (i = 0; i < globalOptData.n; i++) { inp >> globalOptData.x[i]; }
    inp >> s1;
    globalOptData.r.resize(globalOptData.n);
    for (i = 0; i < globalOptData.n; i++) { inp >> globalOptData.r[i]; }
    inp >> s1 >> kp >> s1;
    p = new double[kp]; zp = new double[kp]; xp = new double[kp];
    for (i = 0; i < kp; i++) inp >> p[i];
    inp.close();

    nx = 2; v = createMatrix(nx, nx); vector<double> xsimpl;
    double cp = 0, cko = 0; k = 0;
    for (i = 0; i < globalOptData.n; i++) {
        k += (1 - globalOptData.r[i]);
        // Защита от логарифма нуля (если данные были введены вручную и есть 0)
        double val = (globalOptData.x[i] > 1e-10) ? globalOptData.x[i] : 1e-10;
        cp += (1 - globalOptData.r[i]) * log(val);
        cko += (1 - globalOptData.r[i]) * pow(log(val), 2);
    }
    double cp_init = cp / k;
    double cko_init = sqrt((cko - cp_init * cp_init * k) / (k - 1));
    xsimpl.push_back(exp(cp_init)); xsimpl.push_back(1.0 / cko_init);

    double q = 0; icount = 0;
    icount = neldermead(xsimpl, eps, WeibullMinFunction);
    q = WeibullMinFunction(xsimpl);

    CovMatrixMleW(globalOptData.n, globalOptData.x, globalOptData.r, xsimpl[0], xsimpl[1], v);

    xplow = new double[kp]; xpup = new double[kp];
    t_crit = t_ppf(1. - (1. - beta) / 2., k - 1);

    double log_c = log(xsimpl[0]); double inv_b = 1.0 / xsimpl[1];
    for (i = 0; i < kp; i++) {
        zp[i] = log(-log(1.0 - p[i]));
        double log_xp = log_c + zp[i] * inv_b;
        xp[i] = xsimpl[0] * pow(-log(1.0 - p[i]), 1.0/xsimpl[1]);
        double se_log_xp = sqrt(v[0][0] + pow(zp[i], 2) * v[1][1] + 2 * zp[i] * v[0][1]);
        xplow[i] = exp(log_xp - t_crit * se_log_xp);
        xpup[i] = exp(log_xp + t_crit * se_log_xp);
    }

    fcum = new double[globalOptData.n]; ycum = new double[globalOptData.n];
    xq = new double[globalOptData.n]; rq = new int[globalOptData.n];
    for (i = 0; i < globalOptData.n; i++) { xq[i] = log(globalOptData.x[i] > 1e-10 ? globalOptData.x[i] : 1e-10); rq[i] = globalOptData.r[i]; }
    cum(globalOptData.n, xq, rq, k, fcum, ycum);

    vector<double> xx, y;
    int nc = 4; int m[] = {k, kp, kp, kp};
    for (i = 0; i < k; i++) { xx.push_back(ycum[i]); y.push_back(log(log(1. / (1. - fcum[i])))); }
    for (i = 0; i < kp; i++) {
        // Защита от log(0) при построении графика
        xx.push_back(log(xplow[i] > 1e-10 ? xplow[i] : 1e-10));
        y.push_back(zp[i]);
    }
    for (i = 0; i < kp; i++) {
        xx.push_back(log(xp[i] > 1e-10 ? xp[i] : 1e-10));
        y.push_back(zp[i]);
    }
    for (i = 0; i < kp; i++) {
        xx.push_back(log(xpup[i] > 1e-10 ? xpup[i] : 1e-10));
        y.push_back(zp[i]);
    }

    ofstream out1("Out/" + ff + ".xout");
    out1 << nc << endl; for (i = 0; i < nc; i++) out1 << m[i] << " "; out1 << endl;
    int km = 0;
    for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << xx[j + km] << " "; km += m[i]; out1 << endl; }
    km = 0;
    for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << y[j + km] << " "; km += m[i]; out1 << endl; }
    out1.close();

    ofstream out("Out/" + ff + ".out");
    out << "Method:" << ff << "\n" << "n=" << globalOptData.n << "\n";
    // ... (Вывод в файл) ...
    out << "cp(c)=" << xsimpl[0] << "\ncko(b)=" << xsimpl[1] << "\nP\n";
    for (i = 0; i < kp; i++) out << p[i] << " ; ";
    out << "\nXplow\n"; for (i = 0; i < kp; i++) out << xplow[i] << " ; ";
    out << "\nXp\n"; for (i = 0; i < kp; i++) out << xp[i] << " ; ";
    out << "\nXpup\n"; for (i = 0; i < kp; i++) out << xpup[i] << " ; ";
    out << "\nv11=" << v[0][0] << "\nv12=" << v[0][1] << "\nv21=" << v[1][0] << "\nv22=" << v[1][1] << "\n";
    out.close();

    delete[] fcum; delete[] ycum; delete[] xq; delete[] rq;
    delete[] xplow; delete[] xpup; delete[] zp; delete[] p; delete[] xp;
    clearMatrix(v, nx); globalOptData.x.clear(); globalOptData.r.clear();
}

void run_MLS(string ff, int ku) {
    int i, j, n, k, kp, km, kmm, nc;
    string s1;
    double *xz, **x, **y, *xplow, *xpup, **v, *yr, **b, **db, *zp, *p, *xp, *fcum, *ycum;
    double cp, cko, vrs, er, beta, se, t_crit;
    int *r;

    ifstream inp("Inp/" + ff + "_inp.txt");
    if (!inp.is_open()) throw std::runtime_error("Cannot open input file");
    inp >> s1 >> n >> s1;
    xz = new double[n]; for (i = 0; i < n; i++) inp >> xz[i];
    inp >> s1; r = new int[n]; for (i = 0; i < n; i++) inp >> r[i];
    inp >> s1 >> kp;
    p = new double[kp]; zp = new double[kp]; xp = new double[kp];
    inp >> s1; for (i = 0; i < kp; i++) inp >> p[i];
    inp.close();
    beta = 0.95;

    for (i = 0; i < n; i++) { if (ku == 1) xz[i] = log(xz[i]); }
    km = 0; for (i = 0; i < n; i++) if (r[i] == 0) km += 1;
    fcum = new double[km]; ycum = new double[km];
    cum(n, xz, r, km, fcum, ycum);

    k = 2; yr = new double[km]; x = createMatrix(km, k); y = createMatrix(km, 1);
    v = createMatrix(km, km); db = createMatrix(k, k); b = createMatrix(k, 1);

    j = 0; for (i = 0; i < n; i++) { if (r[i] == 0) { y[j][0] = xz[i]; j++; } }
    standart(km, ycum, cp, cko);

    for (i = 0; i < km; i++) {
        for (j = i; j < km; j++) {
            if (ku == 0) ordern(n, fcum[i], fcum[j], er, vrs);
            if (ku == 1) orderw(n, fcum[i], fcum[j], er, vrs);
            v[j][i] = vrs; v[i][j] = vrs;
        }
        x[i][0] = 1;
        if (ku == 0) ordern(n, fcum[i], fcum[i], er, vrs);
        if (ku == 1) orderw(n, fcum[i], fcum[i], er, vrs);
        x[i][1] = er;
    }

    MleastSquare_weight(km, k, x, y, v, db, b, yr);

    double sigma_hat = b[1][0];
    double variance_factor = sigma_hat * sigma_hat;
    for(int ii=0; ii<k; ++ii) {
        for(int jj=0; jj<k; ++jj) {
            db[ii][jj] *= variance_factor;
        }
    }

    xplow = new double[kp]; xpup = new double[kp];
    t_crit = t_ppf(1. - (1. - beta) / 2., km - 2);

    for (i = 0; i < kp; i++) {
        if (ku == 0) zp[i] = norm_ppf(p[i]);
        if (ku == 1) zp[i] = log(log(1. / (1. - p[i])));
        xp[i] = b[0][0] + b[1][0] * zp[i];
        se = sqrt(db[0][0] + pow(zp[i], 2) * db[1][1] + 2 * zp[i] * db[0][1]);
        xplow[i] = xp[i] - t_crit * se; xpup[i] = xp[i] + t_crit * se;
    }

    nc = 4; int m[] = {km, kp, kp, kp}; vector<double> xx, yy;
    for (i = 0; i < km; i++) {
        if (ku == 0) yy.push_back(norm_ppf(fcum[i]));
        if (ku == 1) yy.push_back(log(log(1. / (1. - fcum[i]))));
        xx.push_back(y[i][0]);
    }
    for (i = 0; i < kp; i++) { xx.push_back(xplow[i]); yy.push_back(zp[i]); }
    for (i = 0; i < kp; i++) { xx.push_back(xp[i]); yy.push_back(zp[i]); }
    for (i = 0; i < kp; i++) { xx.push_back(xpup[i]); yy.push_back(zp[i]); }

    ofstream out1("Out/" + ff + ".xout");
    out1 << nc << endl; for (i = 0; i < nc; i++) out1 << m[i] << " "; out1 << endl;
    kmm = 0; for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << xx[j + kmm] << " "; kmm += m[i]; out1 << endl; }
    kmm = 0; for (i = 0; i < nc; i++) { for (j = 0; j < m[i]; j++) out1 << yy[j + kmm] << " "; kmm += m[i]; out1 << endl; }
    out1.close();

    ofstream out("Out/" + ff + ".out");
    out << "Method:" << ff << "\n" << "n=" << n << "\n";
    out << "cp*=" << cp << "\ncko*=" << cko << "\ncp=" << b[0][0] << "\ncko=" << b[1][0] << "\n";
    out << "P\n"; for (i = 0; i < kp; i++) out << p[i] << " ; ";
    out << "\nXplow\n"; for (i = 0; i < kp; i++) out << xplow[i] << " ; ";
    out << "\nXp\n"; for (i = 0; i < kp; i++) out << xp[i] << " ; ";
    out << "\nXpup\n"; for (i = 0; i < kp; i++) out << xpup[i] << " ; ";
    out << "\nv11=" << db[0][0] << "\nv12=" << db[0][1] << "\nv22=" << db[1][1] << "\n";
    out.close();

    delete[] xz; delete[] r; delete[] fcum; delete[] ycum;
    clearMatrix(x, km); clearMatrix(y, km); clearMatrix(v, km);
    clearMatrix(db, k); clearMatrix(b, k);
    delete[] yr; delete[] zp; delete[] p; delete[] xplow; delete[] xpup; delete[] xp;
}

// --- MINIMIZATION AND MATRIX FUNCTIONS (unchanged) ---

double NormalMinFunction(vector<double> xsimpl) {
    double s1, s2, s3, s4, z, psi, p, d, c1, c2;
    int i, kx;
    s1 = 0; s2 = 0; s3 = 0; s4 = 0; kx = 0;
    if (xsimpl[1] <= 0) return 1e10;

    for (i = 0; i < globalOptData.n; i++) {
        z = (globalOptData.x[i] - xsimpl[0]) / xsimpl[1];
        d = norm_pdf(z);
        p = norm_cdf(z);
        if (z > 4.0) psi = z;
        else { if (p > 0.9999999) p = 0.9999999; psi = d / (1. - p); }
        s1 += (1. - globalOptData.r[i]) * (globalOptData.x[i] - xsimpl[0]);
        s2 += (1. - globalOptData.r[i]) * pow(globalOptData.x[i] - xsimpl[0], 2);
        s3 += globalOptData.r[i] * psi;
        s4 += globalOptData.r[i] * psi * z;
        kx += 1 - globalOptData.r[i];
    }
    c1 = s1 + xsimpl[1] * s3;
    c2 = s2 + pow(xsimpl[1], 2) * (s4 - kx);
    z = c1 * c1 + c2 * c2;
    return z;
}

double WeibullMinFunction(vector<double> xsimpl) {
    double c = xsimpl[0];
    double b = xsimpl[1];
    if (c <= 0 || b <= 0) return 1e10;

    double logL = 0.0;
    int k = 0;
    for (int i = 0; i < globalOptData.n; i++) {
        double x = globalOptData.x[i];
        // Защита от 0
        if (x <= 0) x = 1e-10;

        double z = pow(x / c, b);

        if (globalOptData.r[i] == 0) {
            k++;
            logL += log(b) - b * log(c) + (b - 1) * log(x) - z;
        } else {
            logL += -z;
        }
    }
    return -logL;
}

void CovMatrixMleN(int n, const vector<double>& x, const vector<int>& r, double a, double s, double **&v) {
    double z, p, d, s1, s2, s3, psi;
    int j, k;
    s1 = 0; s2 = 0; s3 = 0; k = 0;

    for (j = 0; j < n; j++) {
        z = (x[j] - a) / s;
        p = norm_cdf(z);
        d = norm_pdf(z);
        if (z > 4.0) psi = z;
        else { if (p > 0.9999999) p = 0.9999999; psi = d / (1 - p); }

        s1 += r[j] * psi * (psi - z);
        s2 += r[j] * psi * z * (z * (psi - z) - 1.0);
        s3 += r[j] * psi * (z * (psi - z) - 1.0);
        k += (1 - r[j]);
    }

    v[0][0] = (k + s1) / n;
    v[0][1] = s3 / n;
    v[1][0] = s3 / n;
    v[1][1] = (2.0 * k + s2) / n;

    double** v_inv = InverseMatrix(v, 2);
    for(int i=0; i<2; ++i) {
        for(int j=0; j<2; ++j) {
            v[i][j] = v_inv[i][j] * (s * s) / n;
        }
    }
    clearMatrix(v_inv, 2);
}

void CovMatrixMleW(int n, const vector<double>& x, const vector<int>& r, double c, double b, double **&v) {
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (r[i] == 0) k++;
    }
    if (k == 0) k = 1;

    double var_logc = 1.1087 / (b * b * k);
    double var_invb = 0.6079 / (b * b * k);
    double covar = 0.2570 / (b * b * k);

    v[0][0] = var_logc;
    v[0][1] = covar;
    v[1][0] = covar;
    v[1][1] = var_invb;
}

void MleastSquare_weight(int n, int k, double **x, double **y, double **v, double **&db, double **&b, double *&yr) {
    int i, j;
    double s;
    double **xt, **vinv, **xt_vinv, **xt_vinv_x;

    vinv = InverseMatrix(v, n);
    xt = TransMatrix(n, k, x);
    xt_vinv = MultiplyMatrix(k, n, n, n, xt, vinv);
    xt_vinv_x = MultiplyMatrix(k, n, n, k, xt_vinv, x);
    db = InverseMatrix(xt_vinv_x, k);
    double **db_xt_vinv = MultiplyMatrix(k, k, k, n, db, xt_vinv);
    b = MultiplyMatrix(k, n, n, 1, db_xt_vinv, y);

    for (i = 0; i < n; i++) { s = 0; for (j = 0; j < k; j++) s += x[i][j] * b[j][0]; yr[i] = s; }

    clearMatrix(xt, k); clearMatrix(vinv, n); clearMatrix(xt_vinv, k);
    clearMatrix(xt_vinv_x, k); clearMatrix(db_xt_vinv, k);
}

void ordern(int n, double pr, double ps, double& er, double& vrs) {
    double p, pr1, ps1, xr, xr1, xr2, xr3, xr4, xr5, xr6, dr, qr, qs;
    double xs1, xs2, xs3, xs4, xs5, xs6, ds, xs;
    double z1, z2, z3, z4, z5, z6, z7;

    p = 1;
    xr = norm_ppf(pr);
    xs = norm_ppf(ps);
    qr = 1. - pr;
    qs = 1. - ps;
    pr1 = pr * p; ps1 = ps * p;

    dr = norm_pdf(xr);
    ds = norm_pdf(xs);

    if (abs(dr) < 1e-10) dr = 1e-10;
    if (abs(ds) < 1e-10) ds = 1e-10;


    xr1 = p / dr; xr2 = xr * xr1 * xr1;
    xr3 = (2. * xr * xr + 1.) * pow((p / dr), 3);
    xr4 = (6. * xr * xr * xr + 7. * xr) * pow((p / dr), 4);
    xr5 = (24. * pow(xr, 4) + 46. * xr * xr + 7.) * pow((p / dr), 5);
    xr6 = (120. * pow(xr, 5) + 326. * xr * xr * xr + 127. * xr) * pow((p / dr), 6);
    xs1 = p / ds; xs2 = xs * xs1 * xs1;
    xs3 = (2. * xs * xs + 1.) * pow((p / ds), 3);
    xs4 = (6. * xs * xs * xs + 7. * xs) * pow((p / ds), 4);
    xs5 = (24. * pow(xs, 4) + 46. * xs * xs + 7.) * pow((p / ds), 5);
    xs6 = (120. * pow(xs, 5) + 326. * xs * xs * xs + 127. * xs) * pow(p / ds, 6);

    er = xr + pr * qr * xr2 / (2. * (n + 2.)) + pr * qr * ((qr - pr) * xr3 / 3. + pr * qr * xr4 / 8.) / pow((n + 2.), 2) + pr * qr * (-(qr - pr) * xr3 / 3. + (pow((qr - pr), 2) - pr * qr) * xr4 / 4. + qr * pr * (qr - pr) * xr5 / 6. + pow((qr * pr), 2) * xr6 / 48.) / pow((n + 2.), 3);

    z1 = (qr - pr) * xr2 * xs1 + (qs - ps) * xr1 * xs2 + pr * qr * xr3 * xs1 / 2. + ps * qs * xr1 * xs3 / 2. + pr * qs * xr2 * xs2 / 2.;
    z1 = z1 * pr * qs / pow((n + 2.), 2);
    z2 = -(qr - pr) * xr2 * xs1 - (qs - ps) * xr1 * xs2 + (pow((qr - pr), 2) - pr * qr) * xr3 * xs1;
    z3 = (pow((qs - ps), 2) - ps * qs) * xr1 * xs3 + (1.5 * (qr - pr) * (qs - ps) + 0.5 * ps * qr - 2. * pr * qs) * xr2 * xs2;
    z4 = (5. / 6.) * pr * qr * (qr - pr) * xr4 * xs1 + (5. / 6.) * ps * qs * (qs - ps) * xr1 * xs4 + (pr * qs * (qr - pr) + .5 * pr * qr * (qs - ps)) * xr3 * xs2;
    z5 = (pr * qs * (qs - ps) + 0.5 * ps * qs * (qr - pr)) * xr2 * xs3 + (1. / 8.) * pow((pr * qr), 2) * xr5 * xs1 + (1. / 8.) * pow((ps * qs), 2) * xr1 * xs5;
    z6 = 0.25 * pr * pr * qr * qs * xr4 * xs2 + 0.25 * pr * ps * qs * qs * xr2 * xs4 + (2. * (pr * pr * qs * qs) + 3. * pr * qr * ps * qs) * xr3 * xs3 / 12.;
    z7 = z2 + z3 + z4 + z5 + z6;
    vrs = z1 + pr * qs * z7 / pow((n + 2.), 3) + pr * qs * xr1 * xs1 / (n + 2.);
}

void orderw(int n, double pr, double ps, double &er, double &vrs) {
    double  qr, qs, xr, xr1, xr2, xr3, xr4, xr5, xr55, xr6, xs;
    double xs1, xs2, xs3, xs4, xs5;
    double z1, z2, z3, z4, z5, z6, z7, a1, b1, c1, d1;

    xr = log(log(1. / (1. - pr)));
    xs = log(log(1. / (1. - ps)));
    qr = 1. - pr;
    qs = 1. - ps;

    double log_qr = log(1. / (1. - pr));
    double log_qs = log(1. / (1. - ps));
    if (abs(log_qr) < 1e-10) log_qr = 1e-10;
    if (abs(log_qs) < 1e-10) log_qs = 1e-10;

    xr1 = 1. / (log_qr * (1. - pr));
    xr2 = xr1 * (1. / (1. - pr) - xr1);
    xr3 = xr2 * xr2 / xr1 + xr1 * (1. / pow((1. - pr), 2) - xr2);
    xr4 = (3. * xr1 * xr2 * xr3 - 2. * pow(xr2, 3)) / pow(xr1, 2) + xr1 * (2. / pow((1. - pr), 3) - xr3);
    xr55 = (-12. * xr1 * xr2 * xr2 * xr3 + 3. * xr1 * xr1 * xr3 * xr3 + 4. * xr1 * xr1 * xr2 * xr4 + 6. * pow(xr2, 4));
    xr5 = xr55 / pow(xr1, 3) + xr1 * (6. / pow(1. - pr, 4) - xr4);
    a1 = -12. * pow(xr2, 3) * xr3 - 12. * xr1 * (2. * xr2 * xr3 * xr3 + xr2 * xr2 * xr4);
    b1 = 6. * xr1 * xr2 * xr3 * xr3 + 6. * xr1 * xr1 * xr3 * xr4;
    c1 = 8. * xr1 * xr2 * xr2 * xr4 + 4. * xr1 * xr1 * (xr3 * xr4 + xr2 * xr5);
    d1 = 24. * pow(xr2, 3) * xr3;
    xr6 = (pow(xr1, 3) * (a1 + b1 + c1 + d1) - 3. * xr1 * xr1 * xr2 * xr55) / pow(xr1, 6) + xr2 * (6. / pow((1. - pr), 4) - xr4) + xr1 * (24. / pow((1. - pr), 5) - xr5);

    xs1 = 1. / (log_qs * (1. - ps));
    xs2 = xs1 * (1. / (1. - ps) - xs1);
    xs3 = xs2 * xs2 / xs1 + xs1 * (1. / pow((1. - ps), 2) - xs2);
    xs4 = (3. * xs1 * xs2 * xs3 - 2. * pow(xs2, 3)) / (xs1 * xs1) + xs1 * (2. / pow((1. - ps), 3) - xs3);
    xs5 = (-12. * xs1 * xs2 * xs2 * xs3 + 3. * xs1 * xs1 * xs3 * xs3 + 4. * xs1 * xs1 * xs2 * xs4 + 6. * pow(xs2, 4)) / pow(xs1, 3) + xs1 * (6. / pow((1. - ps), 4) - xs4);

    z1 = pr * qr * xr2 / (2. * (n + 2.));
    z2 = pr * qr * ((qr - pr) * xr3 / 3. + pr * qr * xr4 / 8.) / pow((n + 2.), 2);
    z3 = -(qr - pr) * xr3 / 3. + (pow((qr - pr), 2) - pr * qr) * xr4 / 4.;
    z4 = qr * pr * (qr - pr) * xr5 / 6. + qr * qr * pr * pr * xr6 / 48.;
    er = xr + z1 + z2 + pr * qr * (z3 + z4) / pow((n + 2.), 3);

    z1 = (qr - pr) * xr2 * xs1 + (qs - ps) * xr1 * xs2 + pr * qr * xr3 * xs1 / 2. + ps * qs * xr1 * xs3 / 2. + pr * qs * xr2 * xs2 / 2.;
    z1 = z1 * pr * qs / pow((n + 2.), 2);
    z2 = -(qr - pr) * xr2 * xs1 - (qs - ps) * xr1 * xs2 + (pow((qr - pr), 2) - pr * qr) * xr3 * xs1;
    z3 = (pow((qs - ps), 2) - ps * qs) * xr1 * xs3 + (1.5 * (qr - pr) * (qs - ps) + 0.5 * ps * qr - 2. * pr * qs) * xr2 * xs2;
    z4 = (5. / 6.) * pr * qr * (qr - pr) * xr4 * xs1 + (5. / 6.) * ps * qs * (qs - ps) * xr1 * xs4 + (pr * qs * (qr - pr) + .5 * pr * qr * (qs - ps)) * xr3 * xs2;
    z5 = (pr * qs * (qs - ps) + .5 * ps * qs * (qr - pr)) * xr2 * xs3 + (1. / 8.) * pr * pr * qr * qr * xr5 * xs1 + (1. / 8.) * ps * ps * qs * qs * xr1 * xs5;
    z6 = 0.25 * pr * pr * qr * qs * xr4 * xs2 + 0.25 * pr * ps * qs * qs * xr2 * xs4 + (2. * (pr * pr * qs * qs) + 3. * pr * qr * ps * qs) * xr3 * xs3 / 12.;
    z7 = z2 + z3 + z4 + z5 + z6;
    vrs = z1 + pr * qs * z7 / pow((n + 2.), 3) + pr * qs * xr1 * xs1 / (n + 2.);
}

std::string runStatisticalTestsLab3() {
    std::stringstream ss;
    ss << std::fixed << std::setprecision(4);
    ss << "=== ЛАБОРАТОРНАЯ РАБОТА №3 ===\n\n";

    // 1. ДЕМОНСТРАЦИЯ ANOVA
    ss << "--- 1. ОДНОФАКТОРНЫЙ ДИСПЕРСИОННЫЙ АНАЛИЗ (ANOVA) ---\n";
    std::vector<std::vector<double>> groups = {
        {12.5, 13.1, 12.8, 13.4, 12.9, 13.2}, // Группа 1
        {14.2, 14.8, 14.5, 15.1, 14.7, 15.3}, // Группа 2
        {13.8, 14.1, 13.9, 14.3, 14.0, 14.2}  // Группа 3
    };
    ss << "Генерируем 3 группы данных (по 6 наблюдений в каждой)\n";
    ss << "Гипотеза H0: средние всех групп равны\n";
    ss << runOneWayANOVA(groups) << "\n\n";

    // 2. ДЕМОНСТРАЦИЯ ШАПИРО-УИЛКА
    ss << "--- 2. КРИТЕРИЙ ШАПИРО-УИЛКА (проверка нормальности) ---\n";
    std::vector<double> normal_data = {1.2, 1.5, 1.8, 2.1, 2.3, 2.5, 2.7, 2.9, 3.1, 3.3};
    std::vector<double> nonnormal_data = {1.0, 1.1, 1.2, 10.5, 1.3, 1.4, 1.5, 12.8, 1.6, 1.7};

    ss << "Тест на нормальных данных:\n" << runShapiroWilkTest(normal_data) << "\n";
    ss << "Тест на данных с выбросами:\n" << runShapiroWilkTest(nonnormal_data) << "\n\n";

    // 3. ДЕМОНСТРАЦИЯ УИЛКОКСОНА
    ss << "--- 3. КРИТЕРИЙ РАНГОВОЙ СУММЫ УИЛКОКСОНА ---\n";
    std::vector<double> before = {12.5, 13.1, 12.8, 13.4, 12.9};
    std::vector<double> after  = {12.7, 13.5, 13.0, 13.8, 13.3};
    ss << "Сравнение 'до' и 'после' (связанные выборки)\n";
    ss << runWilcoxonRankSumTest(before, after);

    return ss.str();
}

std::string runOneWayANOVA(const std::vector<std::vector<double>>& groups, double alpha) {
    std::stringstream ss;

    int k = groups.size(); // Число групп
    std::vector<int> n(k); // Размеры групп

    // Вычисление средних и общих параметров
    double grand_mean = 0.0;
    int total_n = 0;

    for (int i = 0; i < k; ++i) {
        n[i] = groups[i].size();
        total_n += n[i];
    }

    // Общая средняя
    for (int i = 0; i < k; ++i) {
        double group_sum = std::accumulate(groups[i].begin(), groups[i].end(), 0.0);
        grand_mean += group_sum;
    }
    grand_mean /= total_n;

    // SS_between (сумма квадратов между группами)
    double ss_between = 0.0;
    for (int i = 0; i < k; ++i) {
        double group_mean = std::accumulate(groups[i].begin(), groups[i].end(), 0.0) / n[i];
        ss_between += n[i] * pow(group_mean - grand_mean, 2);
    }

    // SS_within (сумма квадратов внутри групп)
    double ss_within = 0.0;
    for (int i = 0; i < k; ++i) {
        double group_mean = std::accumulate(groups[i].begin(), groups[i].end(), 0.0) / n[i];
        for (double x : groups[i]) {
            ss_within += pow(x - group_mean, 2);
        }
    }

    // Степени свободы
    int df_between = k - 1;
    int df_within = total_n - k;

    // Средние квадратыч
    double ms_between = ss_between / df_between;
    double ms_within = ss_within / df_within;

    // F-статистика
    double F_stat = ms_within > 0 ? ms_between / ms_within : 0.0;

    // Критическое значение
    boost::math::fisher_f_distribution<> f_dist(df_between, df_within);
    double F_critical = quantile(f_dist, 1.0 - alpha);
    double p_value = 1.0 - cdf(f_dist, F_stat);

    // Вывод
    ss << "ANOVA Таблица:\n";
    ss << "Источник   | SS       | df | MS       | F\n";
    ss << "-----------+----------+----+----------+---------\n";
    ss << "Между      | " << std::setw(8) << ss_between << " | " << df_between << "  | " << std::setw(8) << ms_between << " | " << F_stat << "\n";
    ss << "Внутри     | " << std::setw(8) << ss_within << " | " << df_within << " | " << std::setw(8) << ms_within << " | \n";
    ss << "-----------+----------+----+----------+---------\n";
    ss << "F-критич. (α=" << alpha << "): " << F_critical << "\n";
    ss << "F-статистика: " << F_stat << "\n";
    ss << "p-значение: " << p_value << "\n";
    ss << "Результат: " << (p_value < alpha ? "ОТКЛОНЯЕМ H0 (средние различаются)" : "НЕ ОТКЛОНЯЕМ H0 (средние равны)") << "\n";

    return ss.str();
}

std::string runShapiroWilkTest(const std::vector<double>& data, double alpha) {
    std::stringstream ss;

    if (data.size() < 3 || data.size() > 5000) {
        return "Ошибка: размер выборки должен быть 3-5000\n";
    }

    // Создаем копию и сортируем
    std::vector<double> x = data;
    std::sort(x.begin(), x.end());
    int n = x.size();

    // Вычисляем W-статистику
    double W = calculateShapiroWilkW(x);

    // === БЛОК-ИСПРАВЛЕНИЕ: защита от NaN ===
    if (std::isnan(W) || std::isinf(W)) {
        ss << "W-статистика: недопустимое значение (возможно, данные вырождены)\n";
        ss << "Результат: Невозможно проверить\n";
        return ss.str();
    }

    // Clamp W, чтобы избежать log(0) или log(negative)
    const double W_clamped = std::max(1e-9, std::min(W, 0.999999999));

    // Ростоновская аппроксимация для n > 50
    if (n > 50) {
        double mu = 0.0038915 * std::log(n) - 0.083751;
        double sigma = std::exp(0.0030302 * std::log(n) - 0.778400);
        double z_stat = (std::log(1.0 - W_clamped) - mu) / sigma;
        double p_value = norm_cdf(z_stat);

        ss << "W-статистика: " << W << "\n";
        ss << "p-значение: " << p_value << "\n";
        ss << "Результат: " << (p_value < alpha ? "ОТКЛОНЯЕМ H0 (данные НЕ нормальны)" : "НЕ ОТКЛОНЯЕМ H0 (данные нормальны)") << "\n";
    } else {
        const std::map<int, double> w_critical_05 = {
            {10, 0.842}, {20, 0.905}, {30, 0.927}, {40, 0.939}, {50, 0.946}
        };
        auto it = w_critical_05.lower_bound(n);
        double W_critical = (it != w_critical_05.end()) ? it->second : 0.95;

        double p_value = 0.05;
        if (W < W_critical) p_value = 0.01;

        ss << "W-статистика: " << W << "\n";
        ss << "W-критическое (α=" << alpha << ", n=" << n << "): ~" << W_critical << "\n";
        ss << "Примерное p-значение: < 0.05\n";
        ss << "Результат: " << (W < W_critical ? "ОТКЛОНЯЕМ H0 (данные НЕ нормальны)" : "НЕ ОТКЛОНЯЕМ H0 (данные нормальны)") << "\n";
    }

    return ss.str();
}


void generateANOVAData(const std::string& filePath) {
    const int numGroups = 3;
    const int groupSize = 8;
    const double means[] = {10.0, 11.5, 12.0};
    const double sigma = 1.2;

    std::random_device rd;
    std::mt19937 gen(rd());

    std::ofstream out(filePath);
    if (!out.is_open()) throw std::runtime_error("Cannot write ANOVA data");

    out << "Groups\n" << numGroups << "\n";
    out << "GroupSize\n" << groupSize << "\n";
    out << "Data\n";

    for (int g = 0; g < numGroups; ++g) {
        std::normal_distribution<> dist(means[g], sigma);
        for (int i = 0; i < groupSize; ++i) {
            out << dist(gen) << " ";
        }
        out << "\n";
    }
    out.close();
}

void generateShapiroData(const std::string& filePath) {
    const int n = 30;
    std::random_device rd;
    std::mt19937 gen(rd());

    std::ofstream out(filePath);
    if (!out.is_open()) throw std::runtime_error("Cannot write Shapiro data");

    out << "SampleSize\n" << n << "\n";
    out << "DataType\nNormal\n"; // или "NonNormal"
    out << "Data\n";

    // Генерируем нормальные данные
    std::normal_distribution<> dist(5.0, 1.5);
    for (int i = 0; i < n; ++i) {
        out << dist(gen) << " ";
        if (i % 10 == 9) out << "\n";
    }
    out.close();
}

void generateWilcoxonData(const std::string& filePath) {
    const int n = 15;
    std::random_device rd;
    std::mt19937 gen(rd());

    std::ofstream out(filePath);
    if (!out.is_open()) throw std::runtime_error("Cannot write Wilcoxon data");

    out << "SampleSize\n" << n << "\n";
    out << "Data\n";

    // Генерируем связанные выборки (до/после)
    std::normal_distribution<> base_dist(10.0, 2.0);
    std::uniform_real_distribution<> effect_dist(0.5, 1.5);

    for (int i = 0; i < n; ++i) {
        double before = base_dist(gen);
        double after = before + effect_dist(gen); // небольшой эффект
        out << before << " " << after << "\n";
    }
    out.close();
}

void generateLab3InputData(const std::string& testId) {
    std::string filePath = "Inp/" + testId + "_inp.txt";
    if (testId == "ANOVA") generateANOVAData(filePath);
    else if (testId == "Shapiro") generateShapiroData(filePath);
    else if (testId == "Wilcoxon") generateWilcoxonData(filePath);
}
std::string runLab3Analysis(int testIndex) {
    std::string fileId;
    try {
        switch (testIndex) {
            case 0: fileId = "ANOVA"; runANOVAFromFile(fileId); break;
            case 1: fileId = "Shapiro"; runShapiroFromFile(fileId); break;
            case 2: fileId = "Wilcoxon"; runWilcoxonFromFile(fileId); break;
            default: return "Error";
        }
        return "Out/" + fileId + "_out.txt";
    } catch (...) {
        return "Error";
    }
}
void runANOVAFromFile(const std::string& fileId) {
    std::string inpPath = "Inp/" + fileId + "_inp.txt";
    std::string outPath = "Out/" + fileId + "_out.txt";

    std::ifstream inp(inpPath);
    std::ofstream out(outPath);
    if (!inp || !out) throw std::runtime_error("File error");

    // Чтение данных
    std::string s1; int numGroups, groupSize;
    inp >> s1 >> numGroups >> s1 >> groupSize >> s1;

    std::vector<std::vector<double>> groups(numGroups);
    for (int g = 0; g < numGroups; ++g) {
        groups[g].resize(groupSize);
        for (int i = 0; i < groupSize; ++i) {
            inp >> groups[g][i];
        }
    }
    inp.close();

    // Запуск анализа
    std::string result = runOneWayANOVA(groups, 0.05);

    // Запись результатов
    out << "=== АНАЛИЗ ANOVA ===\n";
    out << "Количество групп: " << numGroups << "\n";
    out << "Размер группы: " << groupSize << "\n";
    out << result;
    out.close();
}


void runShapiroFromFile(const std::string& fileId) {
    std::string inpPath = "Inp/" + fileId + "_inp.txt";
    std::string outPath = "Out/" + fileId + "_out.txt";

    std::ifstream inp(inpPath);
    std::ofstream out(outPath);
    if (!inp || !out) throw std::runtime_error("File error");

    // Чтение данных
    std::string s1, dataType; int n;
    inp >> s1 >> n >> s1 >> dataType >> s1;

    std::vector<double> data(n);
    for (int i = 0; i < n; ++i) {
        inp >> data[i];
    }
    inp.close();

    // Запуск анализа
    std::string result = runShapiroWilkTest(data, 0.05);

    // Запись результатов
    out << "=== АНАЛИЗ ШАПИРО-УИЛКА ===\n";
    out << "Размер выборки: " << n << "\n";
    out << "Тип данных: " << dataType << "\n";
    out << result;
    out.close();
}

// --- Уилкоксон с файловым вводом ---

void runWilcoxonFromFile(const std::string& fileId) {
    std::string inpPath = "Inp/" + fileId + "_inp.txt";
    std::string outPath = "Out/" + fileId + "_out.txt";

    std::ifstream inp(inpPath);
    std::ofstream out(outPath);
    if (!inp || !out) throw std::runtime_error("File error");

    // Чтение данных
    std::string s1; int n;
    inp >> s1 >> n >> s1;

    std::vector<double> before(n), after(n);
    for (int i = 0; i < n; ++i) {
        inp >> before[i] >> after[i];
    }
    inp.close();

    // Запуск анализа
    std::string result = runWilcoxonRankSumTest(before, after, 0.05);

    // Запись результатов
    out << "=== АНАЛИЗ УИЛКОКСОНА ===\n";
    out << "Размер выборки: " << n << "\n";
    out << result;
    out.close();
}


std::string formatLab3Output(const std::string& filePath) {
    std::ifstream file(filePath);
    if (!file.is_open()) return "Ошибка: не удалось открыть файл " + filePath;

    std::stringstream ss;
    ss << file.rdbuf();
    file.close();

    return ss.str();
}

bool loadShapiroCoefficients(const std::string& filename = "") {
    if (shapiroTableLoaded) return true;

    shapiroTable = {
        {3,  {0.70710678}},
        {4,  {0.68713710, 0.16761353}},
        {5,  {0.66456282, 0.24130686, 0.0}},
        {6,  {0.64310469, 0.28063399, 0.08749739}},
        {7,  {0.62327113, 0.30305058, 0.14016316, 0.0}},
        {8,  {0.60518059, 0.31641760, 0.17442468, 0.05401918}},
        {9,  {0.58875774, 0.32443229, 0.19763000, 0.09886001, 0.0}},
        {10, {0.57357553, 0.32911618, 0.21410239, 0.13060179, 0.04392986}},
        {11, {0.56021548, 0.33152018, 0.22602649, 0.15368407, 0.08121579, 0.0}},
        {12, {0.54751006, 0.33254215, 0.23470395, 0.17063368, 0.11223577, 0.03715369}},
        {13, {0.53586831, 0.33287325, 0.24133237, 0.18321341, 0.13768949, 0.09108993, 0.03075285}},
        {14, {0.52514852, 0.33249377, 0.24657251, 0.19261499, 0.15913135, 0.12736948, 0.07436612, 0.02475587}},
        {15, {0.51528093, 0.33149033, 0.25063805, 0.19953149, 0.17686039, 0.15625179, 0.11283661, 0.06394086, 0.02075587}},
        {16, {0.50592086, 0.32995596, 0.25365960, 0.20453151, 0.19144600, 0.18000173, 0.13845423, 0.09456476, 0.05391650, 0.01736630}},
        {17, {0.49699313, 0.32798552, 0.25573574, 0.20807089, 0.20349352, 0.20045563, 0.15991453, 0.12136246, 0.08070517, 0.04527773, 0.01407432}},
        {18, {0.48850486, 0.32569585, 0.25692644, 0.21042777, 0.21344532, 0.21735145, 0.17824253, 0.14494062, 0.10510820, 0.06972947, 0.03910090, 0.00903789}},
        {19, {0.48035413, 0.32310962, 0.25728200, 0.21178336, 0.22164432, 0.23214184, 0.19419144, 0.16626275, 0.12732189, 0.09304963, 0.06260681, 0.03430478, 0.00823403}},
        {20, {0.47254917, 0.32023506, 0.25693754, 0.21230360, 0.22826422, 0.24505600, 0.20850087, 0.18602053, 0.14763050, 0.11471771, 0.08425875, 0.05580344, 0.02994125, 0.00717965}},
        {21, {0.46491249, 0.31718538, 0.25597981, 0.21206547, 0.23346458, 0.25619469, 0.22150991, 0.20454435, 0.16641202, 0.13521991, 0.10515555, 0.07686238, 0.05084224, 0.02674037, 0.00642729}},
        {22, {0.45749274, 0.31396826, 0.25447535, 0.21113770, 0.23739184, 0.26652309, 0.23340258, 0.22197544, 0.18393547, 0.15488305, 0.12547056, 0.09777208, 0.07259590, 0.04845404, 0.02421568, 0.00578250}},
        {23, {0.45026365, 0.31058922, 0.25247639, 0.20958951, 0.24018255, 0.27554091, 0.24433003, 0.23842934, 0.20041517, 0.17213956, 0.14423418, 0.11798547, 0.09328054, 0.06963103, 0.04603196, 0.02210302, 0.00521883}},
        {24, {0.44321925, 0.30705303, 0.25002770, 0.20748263, 0.24197048, 0.28350878, 0.25436192, 0.25395350, 0.21602668, 0.18839169, 0.16158193, 0.13710180, 0.11314530, 0.08983162, 0.06727739, 0.04459261, 0.02088991, 0.00472520}},
        {25, {0.43634704, 0.30336331, 0.24717462, 0.20487618, 0.24288527, 0.28996453, 0.26342995, 0.26857996, 0.23093668, 0.20277567, 0.17737712, 0.15437050, 0.13211705, 0.11067999, 0.09012281, 0.07061608, 0.05133341, 0.03234973, 0.01374457, 0.00347406}},
        {26, {0.42963992, 0.29952371, 0.24405993, 0.20182438, 0.24296184, 0.29529423, 0.27151069, 0.28234373, 0.24530029, 0.21641172, 0.19229727, 0.17062154, 0.14969919, 0.12953871, 0.11014714, 0.09154297, 0.07384360, 0.05710424, 0.04142515, 0.02674037, 0.00642729}},
        {27, {0.42308699, 0.29553785, 0.24071209, 0.19838012, 0.24232764, 0.29954506, 0.27868270, 0.29515236, 0.25926429, 0.22961379, 0.20640839, 0.18586018, 0.16606526, 0.14701990, 0.12871540, 0.11114214, 0.09430147, 0.07820973, 0.06290375, 0.04843260, 0.03485829, 0.00205945}},
        {28, {0.41668516, 0.29140913, 0.23697482, 0.19459217, 0.24102066, 0.30285604, 0.28500639, 0.30693936, 0.27295226, 0.24237586, 0.21965627, 0.20065031, 0.18235157, 0.16475326, 0.14784966, 0.13163478, 0.11610368, 0.10125565, 0.08709394, 0.07362675, 0.06086676, 0.04883107, 0.00140887}},
        {29, {0.41042287, 0.28714177, 0.23344547, 0.19050782, 0.23915623, 0.30534741, 0.29064314, 0.31775635, 0.28619939, 0.25469387, 0.23224540, 0.21445336, 0.19736742, 0.18097619, 0.16526653, 0.15023441, 0.13585074, 0.12216811, 0.10924654, 0.09714378, 0.08561705, 0.07468390, 0.06436869, 0.05470785, 0.04575176, 0.03755845, 0.03020082, 0.02376528, 0.01835774, 0.00101836}},
        {30, {0.40429338, 0.28273986, 0.22956734, 0.18616852, 0.23680169, 0.30711377, 0.29564823, 0.32764011, 0.29922681, 0.26914822, 0.24681023, 0.23007953, 0.21391317, 0.19826835, 0.18311075, 0.16841043, 0.15414532, 0.14029134, 0.12682713, 0.11373502, 0.10100054, 0.08861286, 0.07656324, 0.06484673, 0.05346249, 0.04243250, 0.03179099, 0.02157966, 0.01185447, 0.00249962, 0.00043887}}
    };

    shapiroTableLoaded = true;
    cout << "[DEBUG] Table loaded with " << shapiroTable.size() << " entries" << endl;
    return true;
}

double calculateShapiroWilkW(const std::vector<double>& sorted_data) {
    int n = sorted_data.size();
    if (n < 3) return 0;

    if (!shapiroTableLoaded) loadShapiroCoefficients();

    double mean = accumulate(sorted_data.begin(), sorted_data.end(), 0.0) / n;
    double denom = 0.0;
    for (double x : sorted_data) denom += pow(x - mean, 2);
    if (denom < 1e-12) return 0;

    int a_size = n / 2;
    vector<double> a;

    auto it = shapiroTable.find(n);
    if (it != shapiroTable.end()) {
        const vector<double>& full_coeffs = it->second;
        a.assign(full_coeffs.begin(), full_coeffs.begin() + min(a_size, (int)full_coeffs.size()));
    } else {
        a.resize(a_size);
        for (int i = 0; i < a_size; ++i) {
            double p = (i + 1.0 - 0.375) / (n + 0.25);
            a[i] = norm_ppf(p);
        }
        double sum_a_sq = 0.0;
        for (double val : a) sum_a_sq += val * val;
        double norm_factor = 1.0 / sqrt(sum_a_sq);
        for (double& val : a) val *= norm_factor;
    }

    if (a.size() != a_size) {
        cerr << "[ERROR] a.size=" << a.size() << " != n/2=" << a_size << endl;
        return 0;
    }

    double numer = 0.0;
    for (int i = 0; i < a_size; ++i) {
        numer += a[i] * (sorted_data[n - 1 - i] - sorted_data[i]);
    }

    return pow(numer, 2) / denom;
}

std::string runWilcoxonRankSumTest(const std::vector<double>& sample1,
                                   const std::vector<double>& sample2,
                                   double alpha) {
    std::stringstream ss;

    if (sample1.size() != sample2.size()) {
        return "Ошибка: выборки должны быть связанными и одинакового размера\n";
    }

    int n = sample1.size();

    // Вычисляем разности
    std::vector<double> diff(n);
    for (int i = 0; i < n; ++i) {
        diff[i] = sample1[i] - sample2[i];
    }

    // Фильтруем нулевые разности
    std::vector<std::pair<double, int>> non_zero;
    for (int i = 0; i < n; ++i) {
        if (fabs(diff[i]) > 1e-10) {
            non_zero.push_back({fabs(diff[i]), i});
        }
    }

    if (non_zero.empty()) {
        return "Ошибка: все разности равны нулю\n";
    }

    // Присваиваем ранги
    std::sort(non_zero.begin(), non_zero.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<double> ranks(diff.size());
    for (size_t i = 0; i < non_zero.size(); ++i) {
        int idx = non_zero[i].second;
        double rank = i + 1;

        // Обработка одинаковых значений (средний ранг)
        size_t j = i;
        while (j + 1 < non_zero.size() && fabs(non_zero[j + 1].first - non_zero[i].first) < 1e-10) {
            ++j;
        }
        if (j > i) {
            double avg_rank = (i + 1 + j + 1) / 2.0;
            for (size_t k = i; k <= j; ++k) {
                ranks[non_zero[k].second] = avg_rank;
            }
        } else {
            ranks[idx] = rank;
        }
        i = j;
    }

    // Сумма рангов положительных разностей
    double W_stat = calculateWilcoxonStatistic(diff, ranks);

    // Критическое значение для n
    double W_critical = n * (n + 1) / 4.0;
    double sigma = sqrt(n * (n + 1) * (2 * n + 1) / 24.0);

    // Для больших n нормальная аппроксимация
    double z = (W_stat - W_critical) / sigma;
    double p_value = 2.0 * (1.0 - norm_cdf(fabs(z)));

    ss << "Размер выборки (после удаления нулей): " << non_zero.size() << "\n";
    ss << "W-статистика: " << W_stat << "\n";
    ss << "Ожидаемое значение: " << W_critical << "\n";
    ss << "p-значение: " << p_value << "\n";
    ss << "Результат: " << (p_value < alpha ? "ОТКЛОНЯЕМ H0 (выборки различаются)" : "НЕ ОТКЛОНЯЕМ H0 (выборки не различаются)") << "\n";

    return ss.str();
}

double calculateWilcoxonStatistic(const std::vector<double>& diff, const std::vector<double>& ranks) {
    double W = 0.0;
    for (size_t i = 0; i < diff.size(); ++i) {
        if (diff[i] > 1e-10) {
            W += ranks[i];
        }
    }
    return W;
}


ShapiroVisualizationData prepareShapiroVisualizationData(
    const std::vector<double>& data,
    double W,
    double p_value) {

    ShapiroVisualizationData vis;
    vis.sample_data = data;
    vis.W = W;
    vis.p_value = p_value;

    // Вычисляем параметры нормального распределения
    double sum = std::accumulate(data.begin(), data.end(), 0.0);
    vis.mean = sum / data.size();
    double sq_sum = 0.0;
    for (double x : data) sq_sum += pow(x - vis.mean, 2);
    vis.std = sqrt(sq_sum / (data.size() - 1));

    double x_min = vis.mean - 3 * vis.std;
    double x_max = vis.mean + 3 * vis.std;
    int points = 200;
    double step = (x_max - x_min) / (points - 1);

    for (int i = 0; i < points; ++i) {
        double x = x_min + i * step;
        vis.x_values.push_back(x);
        double exponent = -0.5 * pow((x - vis.mean) / vis.std, 2);
        double y = (1.0 / (vis.std * sqrt(2 * M_PI))) * exp(exponent);
        vis.y_values.push_back(y);
    }

    return vis;
}


