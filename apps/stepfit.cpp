//
// Created by yuanjie on 10/6/26.
//

#include <fstream>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <omp.h>
#include <ctime>
#include "hmm_gmm.h"
#include "stepfit.h"

int train(const int argc, char* argv[]) {
    int batch_size = 20;
    int sampling = 300;
    int iterations = 50;
    int max_band = 30;
    int beam = 64;
    std::string mode = "train";
    std::string method = "etp";
    std::string input = "/home/yuanjie/Projects/4sU/data/T7-ampR_control.bin";
    std::string output = "/home/yuanjie/Projects/4sU/model/T7-ampR_control.train.json";
    std::string model_js = "/home/yuanjie/Projects/4sU/model/T7-ampR_control.json";
    int i = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "--mode train|infer --input reads.bin --model model.json --output NEW_FILE\n"
                         "--batch-size 20 --method e|et|etp --iter-max 50 --sampling-number 300\n"
                         "--band 30 (training) --beam 64 (exact within reference band)\n";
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
        else if (arg == "--beam") beam = std::stoi(value);
        else throw std::invalid_argument("Unknown option: " + arg);
    }
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "HMM: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    std::cout << "Active Threads: " << omp_get_num_threads() << std::endl;
    if (input.empty() || model_js.empty() || output.empty())
        throw std::invalid_argument("--input, --model and --output are required");
    if (mode != "train" && mode != "infer") throw std::invalid_argument("Unknown mode");

    std::cout << "mode:" << mode << " model:" << model_js << " input:" << input << " output:" << output << '\n';
    StepFitHMMGMM hmm;
    hmm.loadModel(model_js);
    if (mode == "train") {
        HMMMethod config;
        config.emission = method.find('e') != std::string::npos;
        config.transition = method.find('t') != std::string::npos;
        config.initial = method.find('p') != std::string::npos;
        hmm.train(input, batch_size, iterations, sampling, config, max_band);
        hmm.saveModel(output);
    } else {
        hmm.infer(input, batch_size, beam, output);
    }
    now = std::chrono::system_clock::now();
    now_c = std::chrono::system_clock::to_time_t(now);
    local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "Finish: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    return 1;
}