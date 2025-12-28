#ifndef MATRIX_H
#define MATRIX_H

double** createMatrix(int rows, int cols);
void clearMatrix(double** a, int n);
double** TransMatrix(int m, int n, double** a);
double** MultiplyMatrix(int rowsa, int colsa, int rowsb, int colsb, double** a, double** b);
double** InverseMatrix(double **a, int n);

#endif