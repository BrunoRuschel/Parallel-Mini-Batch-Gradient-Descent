#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 16000


double predict(double x, double w, double b) {
    return w * x + b;
}

void mini_batch_gradient_descent(double *x_data, double *y_data, int data_size,
                                 int num_epochs, double lr, int batch_size, double *w, double *b) {
    
    double initial_time = omp_get_wtime();
    // epochs loop
    for (int epoch = 0; epoch < num_epochs; epoch++) {
        
        // Loop sobre os mini-batches
        for (int i = 0; i < data_size; i += batch_size) {
            
            double w_gradient = 0.0;
            double b_gradient = 0.0;
            
            // Define o tamanho real do batch, caso seja menor que o padrão no final dos dados
            int current_batch_size = (i + batch_size <= data_size) ? batch_size : (data_size - i);

            // Calcula os gradientes para o mini-batch atual
            int j = 0;
            #pragma omp parallel private(j) shared(x_data, y_data, w, b, i) reduction(+: w_gradient, b_gradient)
            {
                #pragma omp for
                for (j = 0; j < current_batch_size; j++) {
                    double x = x_data[i + j];
                    double y_true = y_data[i + j];
                    
                    double y_pred = predict(x, *w, *b);
                    
                    w_gradient += (y_pred - y_true) * x;
                    b_gradient += (y_pred - y_true);
                }
            }
            
            // Normaliza os gradientes pela quantidade de elementos no mini-batch
            w_gradient /= current_batch_size;
            b_gradient /= current_batch_size;
            
            // Atualiza os parâmetros do modelo (peso e bias)
            *w -= lr * w_gradient;
            *b -= lr * b_gradient;
        }
        
        if (epoch % 100 == 0) {
            printf("Epoch %d: Peso = %.4f, Bias = %.4f\n", epoch, *w, *b);
        }
    }
    
    printf("\nTreinamento concluido!\n");
    printf("Parametros finais: Peso = %.4f, Bias = %.4f\n", *w, *b);
    printf("\nTempo final: %f", omp_get_wtime() - initial_time);
}

    int main() {
        
        /*// Dados de treinamento
        double x_data[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
        double y_data[]= {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0};
        int data_size = sizeof(x_data) / sizeof(x_data[0]);*/

        double x_data[N];
        double y_data[N];
        int data_size = N;
        
        for (int i = 0; i < N; i++) {
            x_data[i] = i + 1;
            y_data[i] = 2.0 * x_data[i]; 
        }

        // Hiperparâmetros
        int num_epochs = 1000;
        double lr = 0.00000001;
        int batch_size = 32; 

        // Inicializa o peso e o bias
        double w = 0.0;
        double b = 0.0;

        mini_batch_gradient_descent(x_data, y_data, data_size, num_epochs, lr, batch_size, &w, &b);

        return 0;
    }