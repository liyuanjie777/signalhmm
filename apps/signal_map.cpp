/*
 *  Project: Signal Map
 *  Author:  Yuanjie Li
 *  Date:    2025-08-07
 *  License: MIT
 */

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <vector>
#include "hmm_gmm.h"
#include "stepfit.h"
#include "view.h"

int main(int argc, char *argv[]) {
    stepfit(argc, argv);
    /*

    const std::string command = argv[1];
    if (command == "viewbin") {
        return viewbin(argc - 1, argv + 1);
    }

    if (command == "train") {
        return train(argc - 1, argv + 1);
    }

    if (command == "--help" || command == "-h") {
        std::cout <<  R"(
        Usage:
          mapsignal viewbin <file> summary <all|N>
          mapsignal viewbin <file> show <index>

        Commands:
          summary all    Print the summary for all
          summary N      Print the summary for N
          show index     Print the current and move table for index item

        Examples:
          mapsignal viewbin ./reads.bin summary all
          mapsignal viewbin ./reads.bin summary 10
          mapsignal viewbin ./reads.bin show 5
        )";

        std::cout << R"(
        Usage:
          mapsignal train --input <file> --model <file> --output <file> [options]

        Required:
          --input FILE            input data file .bin
          --model FILE            model file .json
          --output FILE           output model file .json

        Options:
          --batch-size N          size of batch, default 1
          --sampling-number N     reads number for training，default 100
          --iter-max N            max iter number，defualt 10
          --band N            band width for gamma matrix, default 20
          --method STRING         update method, defualt te
                                    e：emission update
                                    t：transition update
                                    p：initial probability update
                                  e.g. te、tep
        Example:
          mapsignal tain --data ./reads.bin --model ./model.json --out ./trained.json \
              --batch-size 20 --sampling-number 1500 \
              --iter-max 50 --band 20 --method te
        )";
        return 0;
    }
    std::cerr << "Unknown command: " << command << '\n';
    */
    return 1;
}
