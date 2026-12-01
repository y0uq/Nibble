#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

class BpeTokenizer;
struct TokenizerData;

class EmbeddedChatTemplate {
public:
    explicit EmbeddedChatTemplate(const std::string & source);
    ~EmbeddedChatTemplate();

    std::vector<int32_t> render(const std::string & request, double reasoning_effort,
                                const BpeTokenizer & bpe, const TokenizerData & tok) const;

private:
    struct Program;
    std::unique_ptr<const Program> program_;
};

} // namespace inkling
