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
    const std::string command = argv[1];
    if (command == "viewbin") {
        return viewbin(argc - 1, argv + 1);
    }

    if (command == "stepfit") {
        return stepfit(argc - 1, argv + 1);
    }

    if (command == "--help" || command == "-h") {
        std::cout << R"(
        Usage:
          fasthmm viewbin <file> summary <all|N>
          fasthmm viewbin <file> show <index>

        Commands:
          summary all    Print the summary for all
          summary N      Print the summary for N
          show index     Print the current and move table for index item

        Examples:
          fasthmm viewbin ./reads.bin summary all
          fasthmm viewbin ./reads.bin summary 10
          fasthmm viewbin ./reads.bin show 5
        )";

        std::cout << R"(
        Usage:
          fasthmm stepfit --mode train|infer|llr --input reads.bin --model model.json --output NEW_FILE
                          --model-1 model1.json --model-2 model2.json
                          --batch-size 30 --method et [e|t|p] --iter-max 100 --sampling-number 100 --band 80
          )";
        return 0;
    }
    std::cerr << "Unknown command: " << command << '\n';
    return 1;
}
