#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// ==========================================
// CONFIGURATIONS USED IN THE TECH REPORT
// ==========================================

// --- PHASE 1: Baseline & Scaling Test ---
// Uncomment this block to test standard scaling:
// #define N 10000000   
// #define K 5           
// #define MAX_ITERS 100 

// --- PHASE 2: Stress Test (Memory Bound) ---
// Currently active block:
#define N 100000000   
#define K 5           
#define MAX_ITERS 10 
// ==========================================

int main() {
    float *puntos_x = (float*)malloc(N * sizeof(float));
    float *puntos_y = (float*)malloc(N * sizeof(float));
    int *asignaciones = (int*)malloc(N * sizeof(int));

    float *centroides_x = (float*)malloc(K * sizeof(float));
    float *centroides_y = (float*)malloc(K * sizeof(float));

    float *suma_x = (float*)malloc(K * sizeof(float));
    float *suma_y = (float*)malloc(K * sizeof(float));
    int *conteo = (int*)malloc(K * sizeof(int));

    
    srand(42); 
    for(int i = 0; i < N; i++) {
        puntos_x[i] = (float)rand() / RAND_MAX;
        puntos_y[i] = (float)rand() / RAND_MAX;
    }

    for(int i = 0; i < K; i++) {
        centroides_x[i] = puntos_x[i];
        centroides_y[i] = puntos_y[i];
    }

    
    int num_threads = omp_get_max_threads();
    printf("Starting K-Means Parallel with %d points using %d threads...\n", N, num_threads);
    
    double start_time = omp_get_wtime();

    
    for(int iter = 0; iter < MAX_ITERS; iter++) {
        
        
        #pragma omp parallel for schedule(static)
        for(int i = 0; i < N; i++) {
            float min_dist = 1e9;
            int mejor_cluster = 0;
            
            for(int j = 0; j < K; j++) {
                float dx = puntos_x[i] - centroides_x[j];
                float dy = puntos_y[i] - centroides_y[j];
                float dist_sq = dx*dx + dy*dy;
                
                if(dist_sq < min_dist) {
                    min_dist = dist_sq;
                    mejor_cluster = j;
                }
            }
            asignaciones[i] = mejor_cluster;
        }

        
        for(int j = 0; j < K; j++) {
            suma_x[j] = 0.0f;
            suma_y[j] = 0.0f;
            conteo[j] = 0;
        }

        /* 
        // Bad option (SoA + Critical)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            int mejor_cluster = asignaciones[i];
            #pragma omp critical
            {
                suma_x[mejor_cluster] += puntos_x[i];
                suma_y[mejor_cluster] += puntos_y[i];
                conteo[mejor_cluster]++;
            }
        }
        */

        /* 
        // Bad option (SoA + Reduction + Dynamic)
        #pragma omp parallel for reduction(+:suma_x[:K], suma_y[:K], conteo[:K]) schedule(dynamic)
        for (int i = 0; i < N; i++) {
            int mejor_cluster = asignaciones[i];
            suma_x[mejor_cluster] += puntos_x[i];
            suma_y[mejor_cluster] += puntos_y[i];
            conteo[mejor_cluster]++;
        }
        */

        /* 
        // Good option (SoA + Reduction + Collapse)
        #pragma omp parallel for collapse(2) reduction(+:suma_x[:K], suma_y[:K], conteo[:K]) schedule(static)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < 1; j++) { // Simulamos anidamiento para forzar el collapse
                int mejor_cluster = asignaciones[i];
                suma_x[mejor_cluster] += puntos_x[i];
                suma_y[mejor_cluster] += puntos_y[i];
                conteo[mejor_cluster]++;
            }
        }
        /*
        
        /* 
        // Bad option (SoA + Atomic)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            int cluster = asignaciones[i];
            #pragma omp atomic
            suma_x[cluster] += puntos_x[i];
            #pragma omp atomic
            suma_y[cluster] += puntos_y[i];
            #pragma omp atomic
            conteo[cluster]++;
        }
        */

        /*
        // Good option (SoA + SIMD + Reduction)
        #pragma omp parallel for simd reduction(+:suma_x[:K], suma_y[:K], conteo[:K]) schedule(static)
        for (int i = 0; i < N; i++) {
            int cluster = asignaciones[i];
            suma_x[cluster] += puntos_x[i];
            suma_y[cluster] += puntos_y[i];
            conteo[cluster]++;
        }
        */

        
         
        // Best option  (SoA + Reduction + Implicit Static)
        #pragma omp parallel for reduction(+:suma_x[:K], suma_y[:K], conteo[:K])
        for(int i = 0; i < N; i++) {
            int cluster = asignaciones[i];
            suma_x[cluster] += puntos_x[i];
            suma_y[cluster] += puntos_y[i];
            conteo[cluster]++;
        }
        
        
        for(int j = 0; j < K; j++) {
            if(conteo[j] > 0) {
                centroides_x[j] = suma_x[j] / conteo[j];
                centroides_y[j] = suma_y[j] / conteo[j];
            }
        }
    }

    double end_time = omp_get_wtime();
    printf("Ending!\n");
    printf("Execution time: %f seconds\n", end_time - start_time);

    free(puntos_x); free(puntos_y); free(asignaciones);
    free(centroides_x); free(centroides_y);
    free(suma_x); free(suma_y); free(conteo);

    return 0;
}