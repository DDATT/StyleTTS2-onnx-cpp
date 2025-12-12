#pragma once
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "cpu_provider_factory.h"
#include "phonemize.h"

#include <any>
#include <map>
#include <optional>
#include <algorithm>

class StyleTTS2 {
public:
    StyleTTS2() = delete;
    StyleTTS2(std::string modelDir, std::string espeakDataDir, bool useCuda);
    virtual ~StyleTTS2();
    std::vector<int16_t> synthesize(std::string text, float speed = 1.0f);
    const float MAX_WAV_VALUE = 32767.0f;

    void LoadStyle(std::string styleFile, std::string predictorFile);
private:
    Ort::Env env_;
    Ort::SessionOptions sessionOptions_;
    Ort::Session plBert_;
    Ort::Session bertEncoder_;
    Ort::Session model_;
	PhonemizerEngine phonemizer;
    int sampleRate_ = 24000;
    std::vector<float> styleEmbedding_;
    std::vector<float> predictorEmbedding_;
};