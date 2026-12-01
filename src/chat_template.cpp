#include "chat_template.hpp"
#include "bpe_tokenizer.hpp"
#include "jinja/parser.h"
#include "json.h"

#include <cmath>
#include <stdexcept>

namespace inkling {
namespace {

common_json template_variables(const std::string & request, double reasoning_effort) {
    // Read the original JSON to preserve the template's ordering of nested tool arguments.
    auto body = common_json::parse(request);
    if (!body.is_object() || !body.contains("messages") ||
        !body["messages"].is_array() || body["messages"].empty()) {
        throw std::runtime_error("Missing or empty 'messages' array");
    }

    auto & messages = body["messages"];
    for (auto & message : messages) {
        if (!message.is_object()) throw std::runtime_error("Each message must be an object");
        if (!message["role"].is_string()) throw std::runtime_error("Each message must have a role");
        if (message["role"] == "developer") message["role"] = "system";

        const auto & content = message["content"];
        if (content.is_array()) {
            for (const auto & part : content) {
                if (part.is_string()) continue;
                if (!part.is_object()) throw std::runtime_error("Invalid text content part");
                if (part.contains("type") && part["type"] != "text" && part["type"] != "input_text") {
                    throw std::runtime_error("The embedded chat template accepts text content only");
                }
            }
        } else if (!content.is_null() && !content.is_string()) {
            throw std::runtime_error("Invalid message content");
        }

        if (message["role"] != "assistant") continue;
        auto & reasoning = message["reasoning_content"];
        if (!reasoning.is_null() && !reasoning.is_string()) {
            throw std::runtime_error("'reasoning_content' must be a string");
        }
        auto & calls = message["tool_calls"];
        if (calls.is_null()) continue;
        if (!calls.is_array()) throw std::runtime_error("'tool_calls' must be an array");
        for (auto & call : calls) {
            if (!call.is_object() || !call["function"].is_object()) {
                throw std::runtime_error("Each tool call must have a function object");
            }
            auto & args = call["function"]["arguments"];
            if (args.is_string()) {
                const auto text = args.get<std::string>();
                args = text.empty() ? common_json::object() : common_json::parse(text);
            }
            if (args.is_null()) args = common_json::object();
            if (!args.is_object()) throw std::runtime_error("Tool arguments must be a JSON object");
        }
    }

    auto & tools = body["tools"];
    if (tools.is_null()) tools = common_json::array();
    if (!tools.is_array()) throw std::runtime_error("'tools' must be an array");
    if (!std::isfinite(reasoning_effort)) throw std::runtime_error("Invalid reasoning effort");
    return common_json::object({{"messages", std::move(body["messages"])}, {"tools", std::move(tools)},
                                {"reasoning_effort", reasoning_effort}, {"add_generation_prompt", true}});
}

std::vector<int32_t> tokenize_rendered(const std::vector<jinja::string_part> & parts,
                                       const BpeTokenizer & bpe, const TokenizerData & tok) {
    std::vector<int32_t> ids;
    std::string plain;
    for (const auto & part : parts) {
        if (part.is_input) {
            plain += part.val;
            continue;
        }
        size_t first = 0;
        for (size_t begin = part.val.find("<|"); begin != std::string::npos;
             begin = part.val.find("<|", begin + 2)) {
            const size_t end = part.val.find("|>", begin + 2);
            if (end == std::string::npos) break;
            const int32_t id = bpe.token_id(part.val.substr(begin, end + 2 - begin));
            if (id < 0 || (size_t)id >= tok.token_types.size() ||
                (tok.token_types[id] != 3 && tok.token_types[id] != 4)) continue;
            plain.append(part.val, first, begin - first);
            bpe.append_plain(plain, ids);
            plain.clear();
            ids.push_back(id);
            first = end + 2;
        }
        // Keep adjacent plain text together across input and template spans so BPE
        // only sees a boundary when we emit an actual control token.
        plain.append(part.val, first, std::string::npos);
    }
    bpe.append_plain(plain, ids);
    return ids;
}

} // namespace

struct EmbeddedChatTemplate::Program {
    std::string source;
    jinja::program ast;

    explicit Program(const std::string & text) {
        if (text.empty()) throw std::runtime_error("GGUF has no tokenizer.chat_template");
        auto lexed = jinja::lexer().tokenize(text);
        ast = jinja::parse_from_tokens(lexed);
        source = std::move(lexed.source);
    }
};

EmbeddedChatTemplate::EmbeddedChatTemplate(const std::string & source)
    : program_(std::make_unique<Program>(source)) {}

EmbeddedChatTemplate::~EmbeddedChatTemplate() = default;

std::vector<int32_t> EmbeddedChatTemplate::render(const std::string & request, double reasoning_effort,
                                                 const BpeTokenizer & bpe, const TokenizerData & tok) const {
    const auto vars = template_variables(request, reasoning_effort);
    jinja::context context(program_->source);
    jinja::global_from_json(context, vars, true);
    jinja::runtime runtime(context);
    const auto output = jinja::runtime::gather_string_parts(runtime.execute(program_->ast));
    return tokenize_rendered(output->as_string().parts, bpe, tok);
}

} // namespace inkling
