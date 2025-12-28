#include "neldermead.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>

using namespace std;

struct SimplexVertex {
    vector<double> x;
    double fx;

    SimplexVertex(int n) : x(n) {}

    // Для сортировки
    bool operator<(const SimplexVertex& other) const {
        return fx < other.fx;
    }
};

void get_centroid(const vector<SimplexVertex>& simplex, vector<double>& centroid, int n, int worst_i) {
    fill(centroid.begin(), centroid.end(), 0.0);
    for (int i = 0; i <= n; ++i) {
        if (i == worst_i) continue;
        for (int j = 0; j < n; ++j) {
            centroid[j] += simplex[i].x[j];
        }
    }
    for (int j = 0; j < n; ++j) {
        centroid[j] /= n;
    }
}

void get_point(const vector<double>& x1, const vector<double>& x2, double coeff, int n, vector<double>& result) {
    for (int j = 0; j < n; ++j) {
        result[j] = (1.0 + coeff) * x1[j] - coeff * x2[j];
    }
}


int neldermead(vector<double>& x0, double eps, function<double(vector<double>)> func) {
    int n = x0.size();

    double alpha = 1.0; // Отражение
    double gamma = 2.0; // Растяжение
    double rho = 0.5;   // Сжатие
    double sigma = 0.5; // Глобальное сжатие

    // Инициализация симплекса (n+1 вершина)
    vector<SimplexVertex> simplex(n + 1, SimplexVertex(n));
    double initial_step = 1.0;

    simplex[0].x = x0;
    simplex[0].fx = func(simplex[0].x);

    for (int i = 1; i <= n; ++i) {
        simplex[i].x = x0;
        simplex[i].x[i - 1] += initial_step;
        simplex[i].fx = func(simplex[i].x);
    }

    vector<double> centroid(n); // Центр тяжести
    vector<double> xr(n); // Отраженная
    vector<double> xe(n); // Растянутая
    vector<double> xc(n); // Сжатая

    int iter_count = 0;
    int max_iter = 5000;

    while (iter_count < max_iter) {
        iter_count++;

        // Сортировка вершин
        sort(simplex.begin(), simplex.end());

        // Проверка критерия остановки (дисперсия значений)
        double std_dev = 0.0;
        double mean_fx = 0.0;
        for (int i = 0; i <= n; ++i) {
            mean_fx += simplex[i].fx;
        }
        mean_fx /= (n + 1);

        for (int i = 0; i <= n; ++i) {
            std_dev += pow(simplex[i].fx - mean_fx, 2);
        }
        std_dev = sqrt(std_dev / (n + 1));

        if (std_dev < eps) {
            break;
        }

        // Вычисление центра тяжести (всех, кроме худшей [n])
        get_centroid(simplex, centroid, n, n);

        // Отражение
        get_point(centroid, simplex[n].x, alpha, n, xr);
        double fxr = func(xr);

        if (simplex[0].fx <= fxr && fxr < simplex[n - 1].fx) {
            simplex[n].x = xr;
            simplex[n].fx = fxr;
            continue;
        }

        // Растяжение
        if (fxr < simplex[0].fx) {
            get_point(centroid, simplex[n].x, gamma, n, xe);
            double fxe = func(xe);
            if (fxe < fxr) {
                simplex[n].x = xe;
                simplex[n].fx = fxe;
            } else {
                simplex[n].x = xr;
                simplex[n].fx = fxr;
            }
            continue;
        }

        // Сжатие
        get_point(centroid, simplex[n].x, rho, n, xc);
        double fxc = func(xc);

        if (fxc < simplex[n].fx) {
            simplex[n].x = xc;
            simplex[n].fx = fxc;
            continue;
        }

        // Глобальное сжатие
        for (int i = 1; i <= n; ++i) {
            for (int j = 0; j < n; ++j) {
                simplex[i].x[j] = simplex[0].x[j] + sigma * (simplex[i].x[j] - simplex[0].x[j]);
            }
            simplex[i].fx = func(simplex[i].x);
        }
    }

    x0 = simplex[0].x;
    return iter_count;
}