#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

class BpeTokenizer;
struct TokenizerData;

struct EmbeddedChatPrompt {
    // Each URL follows the text chunk at the same index, with one final text chunk.
    std::vector<std::vector<int32_t>> text_chunks;
    std::vector<std::string> image_urls;
};

class EmbeddedChatTemplate {
public:
    explicit EmbeddedChatTemplate(const std::string & source);
    ~EmbeddedChatTemplate();

    EmbeddedChatPrompt render(const std::string & request, double reasoning_effort,
                              const BpeTokenizer & bpe, const TokenizerData & tok) const;

private:
    struct Program;
    std::unique_ptr<const Program> program_;
};

} // namespace inkling
