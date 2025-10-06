#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

double predict(double x, double w, double b) {
    return w * x + b;
}

void shuffle(double *x, double *y, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        double tmpx = x[i];
        x[i] = x[j];
        x[j] = tmpx;
        double tmpy = y[i];
        y[i] = y[j];
        y[j] = tmpy;
    }
}

void mini_batch_gradient_descent(double *x_data, double *y_data, int data_size,
                                 int num_epochs, double lr, int batch_size, double *w, double *b) {
    
    double initial_time = omp_get_wtime();
    // epochs loop
    for (int epoch = 0; epoch < num_epochs; epoch++) {

        shuffle(x_data, y_data, data_size);

        // loop sobre os mini-batches
        for (int i = 0; i < data_size; i += batch_size) {
            
            double w_gradient = 0.0;
            double b_gradient = 0.0;
            
            // define o tamanho real do batch, caso seja menor que o padrão no final dos dados
            int current_batch_size = (i + batch_size <= data_size) ? batch_size : (data_size - i);

            // calcula os gradientes para o mini-batch atual
            #pragma omp parallel for reduction(+:w_gradient, b_gradient)
            for (int j = 0; j < current_batch_size; j++) {
                double x = x_data[i + j];
                double y_true = y_data[i + j];
                
                double y_pred = predict(x, *w, *b);
                
                w_gradient += (y_pred - y_true) * x;
                b_gradient += (y_pred - y_true);
            }
            
            // normaliza os gradientes pela quantidade de elementos no mini-batch
            w_gradient /= current_batch_size;
            b_gradient /= current_batch_size;
            
            // atualiza os parâmetros do modelo (peso e bias)
            *w -= lr * w_gradient;
            *b -= lr * b_gradient;
        }
        
        if (epoch % 100 == 0) {
            printf("Epoch %d: Peso = %.4f, Bias = %.4f\n", epoch, *w, *b);
        }
    }
    
    printf("\nTreinamento concluido!\n");
    printf("Parametros finais: Peso = %.4f, Bias = %.4f\n", *w, *b);
    printf("\nTempo final: %f\n", omp_get_wtime() - initial_time);
}

int main(int argc, char *argv[]) {
    if (argc != 4) {
        fprintf(stderr, "Uso: %s <data_size> <batch_size> <num_epochs>\n", argv[0]);
        return 1;
    }

    int data_size = atoi(argv[1]);
    int batch_size = atoi(argv[2]);
    int num_epochs = atoi(argv[3]);

    double *x_data = malloc(data_size * sizeof(double));
    double *y_data = malloc(data_size * sizeof(double));

    for (int i = 0; i < data_size; i++) {
        x_data[i] = i + 1;
        y_data[i] = 3.15 * x_data[i]; 
    }

    // guardar máximos originais
    double max_x = x_data[data_size - 1];
    double max_y = y_data[data_size - 1];

    // normalização de x e y para
    for (int i = 0; i < data_size; i++) {
        x_data[i] /= max_x;
        y_data[i] /= max_y;
    }

    double lr = 0.1;

    double w = 0.0;
    double b = 0.0;

    mini_batch_gradient_descent(x_data, y_data, data_size, num_epochs, lr, batch_size, &w, &b);

    // conversão de volta para escala original
    double w_real = w * (max_y / max_x);
    double b_real = b * max_y;

    printf("\n--- Parametros (escala normalizada) ---\n");
    printf("w' = %.6f, b' = %.6f\n", w, b);

    printf("\n--- Parametros convertidos para escala original ---\n");
    printf("w (real) = %.6f, b (real) = %.6f\n", w_real, b_real);

    free(x_data);
    free(y_data);

    return 0;
}
