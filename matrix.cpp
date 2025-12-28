#include "matrix.h"
#include <stdexcept>
#include <vector>

double** createMatrix(int rows, int cols) {
    double** a = new double* [rows];
    for (int i = 0; i < rows; i++) {
        a[i] = new double[cols];
        for (int j = 0; j < cols; j++) {
            a[i][j] = 0.0;
        }
    }
    return a;
}

void clearMatrix(double** a, int n) {
    if (!a) return;
    for (int i = 0; i < n; i++) {
        delete[] a[i];
    }
    delete[] a;
}

double** TransMatrix(int m, int n, double** a) {
    double** b = createMatrix(n, m);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            b[i][j] = a[j][i];
        }
    }
    return b;
}

double** MultiplyMatrix(int rowsa, int colsa, int rowsb, int colsb, double** a, double** b) {
    if (colsa != rowsb) return nullptr;

    double** c = createMatrix(rowsa, colsb);
    for (int k = 0; k < colsb; k++) {
        for (int i = 0; i < rowsa; i++) {
            double t = 0;
            for (int j = 0; j < rowsb; j++) {
                t += a[i][j] * b[j][k];
            }
            c[i][k] = t;
        }
    }
    return c;
}

double **InverseMatrix(double **a, int n) {
    // Создаем копию, чтобы не портить оригинал
    double** acopy = createMatrix(n, n);
    for(int i=0; i<n; ++i)
        for(int j=0; j<n; ++j)
            acopy[i][j] = a[i][j];

    double** e = createMatrix(n, n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            e[i][j] = (i == j) ? 1.0 : 0.0;
        }

    for (int k = 0; k < n; k++) {
        double temp = acopy[k][k];
        if (std::abs(temp) < 1e-12) {
            // Поиск ненулевого элемента для замены
            int pivot = -1;
            for(int i = k + 1; i < n; ++i) {
                if (std::abs(acopy[i][k]) > 1e-12) {
                    pivot = i;
                    break;
                }
            }
            if (pivot == -1) {
                clearMatrix(acopy, n);
                clearMatrix(e, n);
                throw std::runtime_error("Matrix is singular (InverseMatrix)");
            }
            // Меняем строки k и pivot
            for(int j=0; j<n; ++j) {
                std::swap(acopy[k][j], acopy[pivot][j]);
                std::swap(e[k][j], e[pivot][j]);
            }
            temp = acopy[k][k];
        }


        for (int j = 0; j < n; j++) {
            acopy[k][j] /= temp;
            e[k][j] /= temp;
        }

        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            temp = acopy[i][k];
            for (int j = 0; j < n; j++) {
                acopy[i][j] -= acopy[k][j] * temp;
                e[i][j] -= e[k][j] * temp;
            }
        }
    }

    clearMatrix(acopy, n);
    return e;
}
