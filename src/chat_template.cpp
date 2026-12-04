#include "chat_template.hpp"
#include "bpe_tokenizer.hpp"
#include "jinja/parser.h"
#include "json.h"

#include <cmath>
#include <stdexcept>
#include <string_view>

namespace inkling {
namespace {

std::string image_url(const common_json & part) {
    const common_json * url_object = &part;
    if (part.contains("image_url")) {
        const auto & image = part["image_url"];
        if (image.is_string()) return image.get<std::string>();
        if (image.is_object()) url_object = &image;
    }
    if (!url_object->contains("url")) return {};
    const auto & url = (*url_object)["url"];
    return url.is_string() ? url.get<std::string>() : std::string{};
}

common_json template_variables(const std::string & request, double reasoning_effort,
                               std::vector<std::string> & image_urls) {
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

        auto & content = message["content"];
        if (content.is_array()) {
            for (auto & part : content) {
                if (part.is_string()) continue;
                if (!part.is_object()) throw std::runtime_error("Invalid message content part");
                if (!part.contains("type")) continue;
                const auto & type = part["type"];
                if (type == "text" || type == "input_text") continue;
                if (type != "image" && type != "input_image" && type != "image_url") {
                    throw std::runtime_error("The embedded chat template accepts text and image content only");
                }
                if (message["role"] != "user" && message["role"] != "tool") {
                    throw std::runtime_error("Image content is only supported for user and tool messages");
                }
                auto url = image_url(part);
                if (url.empty()) throw std::runtime_error("Missing image URL");
                image_urls.push_back(std::move(url));
                // The Inkling template only reads the type and emits one placeholder per part.
                part = common_json::object({{"type", "image"}});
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

std::vector<std::vector<int32_t>> tokenize_rendered(const std::vector<jinja::string_part> & parts,
                                                    const BpeTokenizer & bpe, const TokenizerData & tok,
                                                    size_t image_count) {
    constexpr std::string_view image_begin = "<|content_image|>";
    constexpr std::string_view image_row = "<|unused_200054|>";
    constexpr std::string_view image_end = "<|end_message|>";
    std::vector<std::vector<int32_t>> chunks(1);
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
            // Only a template-owned Inkling image block can consume an image. Keep the
            // wrapper tokens and let the scheduler prefill real rows in place of the marker.
            if (begin >= image_begin.size() &&
                part.val.compare(begin - image_begin.size(), image_begin.size(), image_begin) == 0 &&
                part.val.compare(begin, image_row.size(), image_row) == 0 &&
                part.val.compare(end + 2, image_end.size(), image_end) == 0) {
                if (chunks.size() > image_count) {
                    throw std::runtime_error("Embedded template emitted more image placeholders than supplied images");
                }
                plain.append(part.val, first, begin - first);
                bpe.append_plain(plain, chunks.back());
                plain.clear();
                chunks.emplace_back();
                first = end + 2;
                continue;
            }
            const int32_t id = bpe.token_id(part.val.substr(begin, end + 2 - begin));
            if (id < 0 || (size_t)id >= tok.token_types.size() ||
                (tok.token_types[id] != 3 && tok.token_types[id] != 4)) continue;
            plain.append(part.val, first, begin - first);
            bpe.append_plain(plain, chunks.back());
            plain.clear();
            chunks.back().push_back(id);
            first = end + 2;
        }
        // Keep adjacent plain text together across input and template spans so BPE
        // only sees a boundary when we emit an actual control token.
        plain.append(part.val, first, std::string::npos);
    }
    if (chunks.size() - 1 != image_count) {
        throw std::runtime_error("Embedded template did not emit an Inkling image placeholder for each supplied image");
    }
    bpe.append_plain(plain, chunks.back());
    return chunks;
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

EmbeddedChatPrompt EmbeddedChatTemplate::render(const std::string & request, double reasoning_effort,
                                                const BpeTokenizer & bpe, const TokenizerData & tok) const {
    EmbeddedChatPrompt prompt;
    const auto vars = template_variables(request, reasoning_effort, prompt.image_urls);
    jinja::context context(program_->source);
    jinja::global_from_json(context, vars, true);
    jinja::runtime runtime(context);
    const auto output = jinja::runtime::gather_string_parts(runtime.execute(program_->ast));
    prompt.text_chunks = tokenize_rendered(output->as_string().parts, bpe, tok, prompt.image_urls.size());
    return prompt;
}

} // namespace inkling
