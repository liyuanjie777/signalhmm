//
// Created by yuanjie on 10/6/26.
//

#include <fstream>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <iomanip>
#include <omp.h>
#include <ctime>
#include "hmm_gmm.h"
#include "stepfit.h"


namespace {
    int train(StepFitHMMGMM& hmm, const HMMMethod& config, const std::string& input, const std::string& output, const int batch_size, const int iterations, const int sampling, const int max_band) {
        hmm.train(input, batch_size, iterations, sampling, config, max_band);
        hmm.saveModel(output);
        return 1;
    }

    int infer(StepFitHMMGMM& hmm, const HMMMethod& config, const std::string& input, const std::string& output, const int batch_size, const int sampling, const int max_band) {
        hmm.infer(input, batch_size, config, max_band, output);
        return 1;
    }

    int likelihood(StepFitHMMGMM& hmm, const HMMMethod& config, const std::string& input, const std::string& output, const int batch_size, const int sampling, const int max_band) {
        hmm.likelihood(input, output, batch_size, sampling, config, max_band);
        return 1;
    }
}

int stepfit(const int argc, char* argv[]) {
    int batch_size = 50;
    int sampling = 50;
    int iterations = 25;
    int max_band = 50;
    std::string mode = "train";
    std::string method = "e";
    std::string model_js = "/home/yuanjie/Projects/4sU/model/T7-ampR_4su.json";
    std::string input = "/home/yuanjie/Projects/4sU/data/T7-ampR_4su_1-1.bin";
    std::string output = "/home/yuanjie/Projects/4sU/model/T7-ampR_4su.train.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "--mode train|infer|likelihood --input reads.bin --model model.json --output NEW_FILE\n"
                         "--batch-size 20 --method e|et|etp --iter-max 50 --sampling-number 300\n"
                         "--band 30\n";
            return 0;
        }
        if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[i];
        if (arg == "--mode") mode = value;
        else if (arg == "--input") input = value;
        else if (arg == "--model") model_js = value;
        else if (arg == "--output") output = value;
        else if (arg == "--method") method = value;
        else if (arg == "--batch-size") batch_size = std::stoi(value);
        else if (arg == "--sampling-number") sampling = std::stoi(value);
        else if (arg == "--iter-max") iterations = std::stoi(value);
        else if (arg == "--band") max_band = std::stoi(value);
        else throw std::invalid_argument("Unknown option: " + arg);
    }
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "HMM: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    std::cout << "Active Threads: " << omp_get_num_threads() << std::endl;
    if (input.empty() || model_js.empty() || output.empty()) throw std::invalid_argument("--input, --model and --output are required");
    if (mode != "train" && mode != "infer" && mode != "likelihood") throw std::invalid_argument("Unknown mode");
    std::cout << "mode:" << mode << '\n' << "model:" << model_js  << '\n' << "input:" << input  << '\n' << "output:" << output << '\n';
    StepFitHMMGMM hmm;
    hmm.loadModel(model_js);
    HMMMethod config;
    config.emission = method.find('e') != std::string::npos;
    config.transition = method.find('t') != std::string::npos;
    config.initial = method.find('p') != std::string::npos;
    if (mode == "train") {
        train(hmm, config, input, output, batch_size, iterations, sampling, max_band);
    } else if (mode == "infer") {
        infer(hmm, config, input, output, batch_size, sampling, max_band);
    }
    else {
        likelihood(hmm, config, input, output, batch_size, sampling, max_band);
    }
    now = std::chrono::system_clock::now();
    now_c = std::chrono::system_clock::to_time_t(now);
    local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "Finish: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    return 1;
}
