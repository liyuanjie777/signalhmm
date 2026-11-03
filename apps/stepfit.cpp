//
// Created by yuanjie on 10/6/26.
//

#include "stepfit.h"
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include "hmm_gmm.h"


namespace {
    int train(StepFitHMMGMM &hmm, const HMMMethod &config, const std::string &input, const std::string &output,
              const int batch_size, const int iterations, const int sampling, const int max_band) {
        hmm.train(input, batch_size, iterations, sampling, config, max_band);
        hmm.saveModel(output);
        return 1;
    }

    int infer(StepFitHMMGMM &hmm, const HMMMethod &config, const std::string &input, const std::string &output,
              const int batch_size, const int sampling, const int max_band) {
        hmm.infer(input, batch_size, config, max_band, output);
        return 1;
    }

    int likelihood(const std::string &model1, const std::string &model2, const HMMMethod &config,
                   const std::string &input, const std::string &output, const int batch_size, const int max_band) {
        StepFitHMMGMM hmm1;
        hmm1.loadModel(model1);
        StepFitHMMGMM hmm2;
        hmm2.loadModel(model2);
        ReadsFile readsfile;
        readsfile.load(input, true);
        std::vector<Read> tags = readsfile.readChunk(batch_size);
        std::ofstream ofile(output, std::ios::out);
        ofile << "uuid\tllr\tlength\n";
        while (tags.size() > 0) {
            std::vector<std::vector<Real>> datas;
            std::vector<std::vector<int>> mvs;
            std::vector<int> lengths;
            for (auto tag: tags) {
                datas.push_back(tag.data);
                mvs.push_back(tag.mv);
                int length = 0;
                for (int i = 0; i < tag.mv.size(); ++i) {
                    if (i == 0 || tag.mv[i] != tag.mv[i - 1]) {
                        length++;
                    }
                }
                lengths.push_back(length);
            }
            std::vector<Real> res1 = hmm1.likelihood(datas, mvs, config, max_band);
            std::vector<Real> res2 = hmm2.likelihood(datas, mvs, config, max_band);
            for (int i = 0; i < tags.size(); ++i) {
                ofile << tags[i].uuid << "\t" << res2[i] - res1[i] << "\t" << lengths[i] << "\n";
            }
            tags = readsfile.readChunk(batch_size);
        }
        return 1;
    }
} // namespace

int stepfit(const int argc, char *argv[]) {
    int batch_size = 50;
    int sampling = 50;
    int iterations = 2;
    int max_band = 100;
    std::string mode = "train";
    std::string method = "et";
    std::string model_js = "/home/yuanjie/Projects/4sU/model/T7-ampR_init.json";
    std::string input = "/home/yuanjie/Projects/4sU/data/T7-ampR_4su_control.bin";
    std::string output = "/home/yuanjie/Projects/4sU/model/T7-ampR_4su_control2.json";
    std::string model1 = "/home/yuanjie/Projects/4sU/model/T7-ampR_4su_control.json";
    std::string model2 = "/home/yuanjie/Projects/4sU/model/T7-ampR_4su_1-10.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "--mode train|infer|likelihood --input reads.bin --model model.json --output NEW_FILE\n"
                         "--batch-size 20 --method e|et|etp --iter-max 50 --sampling-number 300\n"
                         "--band 30\n";
            return 0;
        }
        if (++i >= argc)
            throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[i];
        if (arg == "--mode")
            mode = value;
        else if (arg == "--input")
            input = value;
        else if (arg == "--model")
            model_js = value;
        else if (arg == "--output")
            output = value;
        else if (arg == "--method")
            method = value;
        else if (arg == "--batch-size")
            batch_size = std::stoi(value);
        else if (arg == "--sampling-number")
            sampling = std::stoi(value);
        else if (arg == "--iter-max")
            iterations = std::stoi(value);
        else if (arg == "--band")
            max_band = std::stoi(value);
        else
            throw std::invalid_argument("Unknown option: " + arg);
    }
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "HMM: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    std::cout << "Active Threads: " << omp_get_max_threads() << std::endl;
    if (input.empty() || model_js.empty() || output.empty())
        throw std::invalid_argument("--input, --model and --output are required");
    if (mode != "train" && mode != "infer" && mode != "likelihood")
        throw std::invalid_argument("Unknown mode");
    std::cout << "mode:" << mode << '\n'
              << "model:" << model_js << '\n'
              << "input:" << input << '\n'
              << "output:" << output << '\n';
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
    } else {
        likelihood(model1, model2, config, input, output, batch_size, max_band);
    }
    now = std::chrono::system_clock::now();
    now_c = std::chrono::system_clock::to_time_t(now);
    local_time;
    localtime_r(&now_c, &local_time);
    std::cout << "Finish: " << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S") << std::endl;
    return 1;
}
