#include <thread>
#include "styletts2.h"



struct MaskResult {
    std::vector<bool> text_mask;         // True là padding, False là token thật
    std::vector<int32_t> attention_mask; // 1 là token thật, 0 là padding
    std::vector<int64_t> shape;          // Kích thước (batch_size, max_seq_len)
};
std::vector<float> LoadBinaryFile(const std::string& filename);
MaskResult GenerateMasks(const std::vector<int64_t>& lengths);

StyleTTS2::StyleTTS2(std::string modelDir, std::string espeakDataDir, bool useCuda)
:plBert_(nullptr), bertEncoder_(nullptr), model_(nullptr), env_(nullptr) 
{
    this->phonemizer.Init("en-us", espeakDataDir);

    env_ = Ort::Env(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING, "StyleTTS2");
    env_.DisableTelemetryEvents();                        

    if (useCuda) {
        // Use CUDA provider
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        sessionOptions_.AppendExecutionProvider_CUDA(cuda_options);
    }

    sessionOptions_.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_DISABLE_ALL);

    sessionOptions_.DisableCpuMemArena();
    sessionOptions_.DisableMemPattern();
    sessionOptions_.DisableProfiling();

    std::string plBertPathString = modelDir + "/plbert_simp.onnx";
    std::string bertEncoderPathString = modelDir + "/bert_encoder.onnx";
    std::string modelPathString = modelDir + "/final_simp.onnx";
    
    #ifdef _WIN32
    std::wstring plbertPath_wstr = std::wstring(plBertPathString.begin(), plBertPathString.end());
    std::wstring bertEncoderPath_wstr = std::wstring(bertEncoderPathString.begin(), bertEncoderPathString.end());
    std::wstring onnx_model_path_wstr = std::wstring(modelPathString.begin(), modelPathString.end());
    auto plBertPath = plbertPath_wstr.c_str();
    auto bertEncoderPath = bertEncoderPath_wstr.c_str();
    auto modelPath = onnx_model_path_wstr.c_str();
    #else
    auto plBertPath = plBertPathString.c_str();
    auto bertEncoderPath = bertEncoderPathString.c_str();
    auto modelPath = modelPathString.c_str();
    #endif
    
    plBert_ = Ort::Session(env_, plBertPath, sessionOptions_);
    bertEncoder_ = Ort::Session(env_, bertEncoderPath, sessionOptions_);
    model_ = Ort::Session(env_, modelPath, sessionOptions_);
}

StyleTTS2::~StyleTTS2() {
}

void StyleTTS2::LoadStyle(std::string styleFile, std::string predictorFile) {
    // Load style embedding
    styleEmbedding_ = LoadBinaryFile(styleFile);
    if (styleEmbedding_.empty()) {
        throw std::runtime_error("Failed to load style embedding from " + styleFile);
    }
    predictorEmbedding_ = LoadBinaryFile(predictorFile);
    if (predictorEmbedding_.empty()) {
        throw std::runtime_error("Failed to load predictor embedding from " + predictorFile);
    }
}

std::vector<int16_t> StyleTTS2::synthesize(std::string text, float speed) {
    // Phonemize input text
    std::vector<int16_t> audioBuffer;

    std::vector<int64_t> tokens = this->phonemizer.text_to_sequence(text);
    tokens.insert(tokens.begin(), 0);

    std::cout << std::endl;
    std::vector<int64_t> textLength = {(int64_t)tokens.size()};
    MaskResult masks = GenerateMasks(textLength);
    std::vector<int32_t> attentionMask = masks.attention_mask;
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(
                        OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);

    std::vector<Ort::Value> plBertInputTensors;
    std::vector<int64_t> phonemeIdsShape{1, (int64_t)tokens.size()};
    plBertInputTensors.push_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, tokens.data(), tokens.size(), phonemeIdsShape.data(),
        phonemeIdsShape.size()));
    plBertInputTensors.push_back(Ort::Value::CreateTensor<int32_t>(
        memoryInfo, attentionMask.data(), attentionMask.size(),
        phonemeIdsShape.data(), phonemeIdsShape.size()));

    std::array<const char *, 2> inputNames = {"input_ids", "attention_mask"};
    std::array<const char *, 1> outputNames = {"bert_dur"};
    // Infer
    auto bertDur = plBert_.Run(
        Ort::RunOptions{nullptr}, inputNames.data(), plBertInputTensors.data(),
        plBertInputTensors.size(), outputNames.data(), outputNames.size());

    const float *bertDurData = bertDur.front().GetTensorData<float>();
    std::vector<int64_t> bertDurShape = bertDur.front().GetTensorTypeAndShapeInfo().GetShape();
    
    // Tính tổng số phần tử trong tensor
    int64_t totalElements = 1;
    for (auto dim : bertDurShape) {
        totalElements *= dim;
    }
    
    // Copy dữ liệu từ pointer vào vector
    std::vector<float> bertDurVector(bertDurData, bertDurData + totalElements);
    
    std::vector<Ort::Value> bertEncoderInputTensors;
    bertEncoderInputTensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, bertDurVector.data(), bertDurVector.size(),
        bertDurShape.data(), bertDurShape.size()));
    std::array<const char *, 1> bertEncoderInputNames = {"input"};
    std::array<const char *, 1> bertEncoderOutputNames = {"d_en"};
    auto dEn = bertEncoder_.Run(
        Ort::RunOptions{nullptr}, bertEncoderInputNames.data(), bertEncoderInputTensors.data(),
        bertEncoderInputTensors.size(), bertEncoderOutputNames.data(), bertEncoderOutputNames.size());
    const float *dEnData = dEn.front().GetTensorData<float>();
    std::vector<int64_t> dEnShape = dEn.front().GetTensorTypeAndShapeInfo().GetShape();
    totalElements = 1;
    for (auto dim : dEnShape) {
        totalElements *= dim;
    }
    
    int64_t batch = dEnShape[0];
    int64_t dim1 = dEnShape[1];
    int64_t dim2 = dEnShape[2];
    std::vector<float> dEnVector(totalElements);
    
    // Thực hiện transpose
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t i = 0; i < dim1; i++) {
            for (int64_t j = 0; j < dim2; j++) {
                // Index cũ: [b, i, j] = b * (dim1 * dim2) + i * dim2 + j
                int64_t oldIdx = b * (dim1 * dim2) + i * dim2 + j;
                // Index mới: [b, j, i] = b * (dim2 * dim1) + j * dim1 + i
                int64_t newIdx = b * (dim2 * dim1) + j * dim1 + i;
                dEnVector[newIdx] = dEnData[oldIdx];
            }
        }
    }
    
    std::vector<int64_t> dEnShapeTransposed = {batch, dim2, dim1};
    std::vector<int64_t> refShape = {1, 128};
    std::vector<float> speedVec = {speed};
    std::vector<Ort::Value> finalModelInputs;
    finalModelInputs.push_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, tokens.data(), tokens.size(), phonemeIdsShape.data(), phonemeIdsShape.size()));

    finalModelInputs.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, dEnVector.data(), dEnVector.size(), dEnShapeTransposed.data(), dEnShapeTransposed.size()));
    
    finalModelInputs.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, predictorEmbedding_.data(), predictorEmbedding_.size(),
        refShape.data(), refShape.size()));

    finalModelInputs.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, styleEmbedding_.data(), styleEmbedding_.size(),
        refShape.data(), refShape.size()));
    finalModelInputs.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, speedVec.data(), speedVec.size(),
        std::vector<int64_t>{1}.data(), 1));

    std::array<const char *, 5> finalInputNames = {"tokens", "d_en", "ref", "s", "speed"};
    std::array<const char *, 1> finalOutputNames = {"output_wav"};
    
    auto audioOutput = model_.Run(
        Ort::RunOptions{nullptr}, finalInputNames.data(), finalModelInputs.data(),
        finalModelInputs.size(), finalOutputNames.data(), finalOutputNames.size()
    );
    const float *audioOutputData = audioOutput.front().GetTensorData<float>();

    std::vector<int64_t> audioOutputShape = audioOutput.front().GetTensorTypeAndShapeInfo().GetShape();
    int64_t audioOutputCount = audioOutputShape[audioOutputShape.size() - 1];
    audioBuffer.reserve(audioOutputCount);
    
    // Convert float audio to int16
    for (int64_t i = 0; i < audioOutputCount; i++) {
        int16_t intAudioValue = static_cast<int16_t>(
            std::clamp(audioOutputData[i] * MAX_WAV_VALUE,
                        static_cast<float>(std::numeric_limits<int16_t>::min()),
                        static_cast<float>(std::numeric_limits<int16_t>::max())));
        audioBuffer.push_back(intAudioValue);
    }

    for (std::size_t i = 0; i < bertEncoderInputTensors.size(); i++) {
        Ort::detail::OrtRelease(bertEncoderInputTensors[i].release());
    }
    for (std::size_t i = 0; i < plBertInputTensors.size(); i++) {
        Ort::detail::OrtRelease(plBertInputTensors[i].release());
    }
	for (std::size_t i = 0; i < finalModelInputs.size(); i++) {
		Ort::detail::OrtRelease(finalModelInputs[i].release());
	}

    for (std::size_t i = 0; i < audioOutput.size(); i++) {
		Ort::detail::OrtRelease(audioOutput[i].release());
	}
    for (std::size_t i = 0; i < bertDur.size(); i++) {
        Ort::detail::OrtRelease(bertDur[i].release());
    }
    for (std::size_t i = 0; i < dEn.size(); i++) {
        Ort::detail::OrtRelease(dEn[i].release());
    }

    return audioBuffer;
}

std::vector<float> LoadBinaryFile(const std::string& filename) {
    // 1. Mở file ở chế độ binary và đặt con trỏ ở cuối file (ate) để lấy kích thước
    std::ifstream file(filename, std::ios::binary | std::ios::ate);

    if (!file.is_open()) {
        std::cerr << "Không thể mở file!" << std::endl;
        return {};
    }

    // 2. Lấy kích thước file
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg); // Quay lại đầu file

    // 3. Tính số lượng phần tử float (kích thước file / 4 bytes)
    std::vector<float> buffer(size / sizeof(float));

    // 4. Đọc dữ liệu trực tiếp vào bộ nhớ của vector
    if (file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        return buffer;
    }

    return {};
}

MaskResult GenerateMasks(const std::vector<int64_t>& lengths)
{
    if (lengths.empty()) {
        return {};
    }

    // 1. Xác định kích thước Batch và Max Length (dynamic length)
    int64_t batch_size = lengths.size();
    
    // Tìm phần tử lớn nhất trong lengths để làm dynamic_length (giống lengths.max() trong Python)
    int64_t max_len = *std::max_element(lengths.begin(), lengths.end());

    // 2. Chuẩn bị bộ nhớ
    MaskResult result;
    result.shape = {batch_size, max_len};
    
    // Resize vector để tránh cấp phát lại nhiều lần
    // Lưu ý: Vector phẳng kích thước = batch_size * max_len
    result.text_mask.resize(batch_size * max_len);
    result.attention_mask.resize(batch_size * max_len);

    // 3. Thực hiện logic so sánh (tương đương logic torch.gt)
    for (int64_t i = 0; i < batch_size; ++i) {
        int64_t current_len = lengths[i];
        
        for (int64_t j = 0; j < max_len; ++j) {
            // Tính index phẳng trong mảng 1 chiều
            int64_t flat_index = i * max_len + j;

            // Logic Python: mask + 1 > length
            // Tương đương: (index hiện tại + 1) > độ dài thực của câu này
            bool is_padding = (j + 1) > current_len;

            // Gán giá trị
            result.text_mask[flat_index] = is_padding;
            
            // attention_mask là đảo ngược của text_mask (~text_mask) và ép kiểu int32
            // Nếu là padding (is_padding=True) -> attention = 0
            // Nếu là token (is_padding=False) -> attention = 1
            result.attention_mask[flat_index] = is_padding ? 0 : 1;
        }
    }

    return result;
}