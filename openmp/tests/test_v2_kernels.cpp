#include "gemm.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    try {
        constexpr std::size_t M = 3, K = 5, N = 4;
        constexpr std::size_t ldx = 7, ldy = 8, ldz = 6;
        constexpr double sentinel = -999.0;
        std::vector<double> x(1 + ldx*K, sentinel), y(1 + ldy*N, sentinel);
        std::vector<double> z(1 + ldz*N, sentinel), expected = z;
        double* X = x.data()+1;
        double* Y = y.data()+1;
        double* Z = z.data()+1;
        for (std::size_t q=0; q<K; ++q)
            for (std::size_t i=0; i<M; ++i) X[i+q*ldx] = static_cast<double>(i+q+1);
        for (std::size_t j=0; j<N; ++j)
            for (std::size_t q=0; q<K; ++q) Y[q+j*ldy] = static_cast<double>(j+q+1);
        for (std::size_t j=0; j<N; ++j)
            for (std::size_t i=0; i<M; ++i) {
                double sum=0;
                for (std::size_t q=0; q<K; ++q) sum += X[i+q*ldx]*Y[q+j*ldy];
                expected[1+i+j*ldz]=sum;
            }
        const auto old_x=x, old_y=y;
        auto reset = [&] {
            std::fill(z.begin(),z.end(),sentinel);
            for (std::size_t j=0; j<N; ++j)
                for (std::size_t i=0; i<M; ++i)
                    Z[i+j*ldz]=std::numeric_limits<double>::quiet_NaN();
        };
        int checks=0;
        for (auto block : {std::size_t(1),std::size_t(2),std::size_t(4),std::size_t(10)}) {
            reset();
            chain::gemm_blocked(X,Y,Z,M,K,N,ldx,ldy,ldz,block);
            if (z!=expected) throw std::runtime_error("original serial padding/reduction failure");
            ++checks;
            reset();
            chain::gemm_blocked_contiguous(X,Y,Z,M,K,N,ldx,ldy,ldz,block);
            if (z!=expected) throw std::runtime_error("contiguous serial padding/reduction failure");
            ++checks;
            reset();
            chain::gemm_blocked_packed(X,Y,Z,M,K,N,ldx,ldy,ldz,block);
            if (z!=expected) throw std::runtime_error("packed serial padding/reduction failure");
            ++checks;
            for (auto kind : {chain::ScheduleKind::static_schedule,
                              chain::ScheduleKind::dynamic, chain::ScheduleKind::guided})
            for (int threads : {1, 2, 4})
            for (int chunk : {0, 1, 2}) {
                const chain::ParallelConfig config{threads,{kind,chunk}};
                reset();
                if (chain::gemm_parallel(X,Y,Z,M,K,N,ldx,ldy,ldz,block,config)!=threads || z!=expected ||
                    x!=old_x || y!=old_y)
                    throw std::runtime_error("original OpenMP padding/reduction failure");
                ++checks;
                reset();
                if (chain::gemm_parallel_contiguous(X,Y,Z,M,K,N,ldx,ldy,ldz,block,config)!=threads || z!=expected ||
                    x!=old_x || y!=old_y)
                    throw std::runtime_error("contiguous OpenMP padding/reduction failure");
                ++checks;
                reset();
                if (chain::gemm_parallel_packed(X,Y,Z,M,K,N,ldx,ldy,ldz,block,config)!=threads || z!=expected ||
                    x!=old_x || y!=old_y)
                    throw std::runtime_error("packed OpenMP padding/reduction failure");
                ++checks;
            }
        }
        reset();
        chain::gemm_unblocked_contiguous(X,Y,Z,M,K,N,ldx,ldy,ldz);
        if (z!=expected || x!=old_x || y!=old_y)
            throw std::runtime_error("unblocked contiguous or input preservation failure");
        ++checks;
        std::cout << "PASS: " << checks << " v2 padded GEMM contracts\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
