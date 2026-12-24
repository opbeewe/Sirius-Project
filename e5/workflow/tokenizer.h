#pragma once

#include <unicode/normalizer2.h>
#include <unicode/locid.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf16.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

class WordPieceTokenizer {
public:
    struct Encoded {
        std::vector<std::int64_t> ids;
        std::vector<std::string> tokens;
    };

    explicit WordPieceTokenizer(const std::filesystem::path& vocab_path) {
        std::ifstream input(vocab_path);
        if (!input) throw std::runtime_error("Cannot open " + vocab_path.string());
        std::string token;
        std::int64_t id = 0;
        while (std::getline(input, token)) vocab_.emplace(token, id++);
        if (vocab_.empty()) throw std::runtime_error("Empty WordPiece vocabulary");
        UErrorCode status = U_ZERO_ERROR;
        nfd_ = icu::Normalizer2::getNFDInstance(status);
        if (U_FAILURE(status)) throw std::runtime_error("Cannot initialize Unicode normalizer");
    }

    Encoded encode(const std::string& text, std::size_t max_length) const {
        if (max_length < 2) throw std::invalid_argument("max_length must be >= 2");
        Encoded result;
        append(result, "[CLS]");
        const icu::UnicodeString source = icu::UnicodeString::fromUTF8(text);
        icu::UnicodeString clean;
        for (int32_t i = 0; i < source.length();) {
            const UChar32 ch = source.char32At(i);
            i += U16_LENGTH(ch);
            if (ch == 0 || ch == 0xFFFD) continue;
            if (ch == '\t' || ch == '\n' || ch == '\r' || u_isUWhiteSpace(ch)) {
                clean.append(static_cast<UChar32>(' '));
            } else if (u_charType(ch) != U_CONTROL_CHAR && u_charType(ch) != U_FORMAT_CHAR) {
                if (is_chinese(ch)) clean.append(static_cast<UChar32>(' '));
                clean.append(ch);
                if (is_chinese(ch)) clean.append(static_cast<UChar32>(' '));
            }
        }
        clean.toLower(icu::Locale::getRoot());
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        nfd_->normalize(clean, normalized, status);
        if (U_FAILURE(status)) throw std::runtime_error("Unicode normalization failed");
        icu::UnicodeString word;
        const auto flush = [&]() {
            if (word.isEmpty()) return;
            split_word(word, result);
            word.remove();
        };
        for (int32_t i = 0; i < normalized.length();) {
            const UChar32 ch = normalized.char32At(i);
            i += U16_LENGTH(ch);
            if (u_charType(ch) == U_NON_SPACING_MARK) continue;
            if (u_isUWhiteSpace(ch)) {
                flush();
            } else if (u_ispunct(ch)) {
                flush();
                icu::UnicodeString punct;
                punct.append(ch);
                split_word(punct, result);
            } else {
                word.append(ch);
            }
        }
        flush();
        if (result.ids.size() >= max_length) {
            result.ids.resize(max_length - 1);
            result.tokens.resize(max_length - 1);
        }
        append(result, "[SEP]");
        return result;
    }

private:
    std::unordered_map<std::string, std::int64_t> vocab_;
    const icu::Normalizer2* nfd_ = nullptr;

    static bool is_chinese(UChar32 ch) {
        return (ch >= 0x4E00 && ch <= 0x9FFF) || (ch >= 0x3400 && ch <= 0x4DBF) ||
               (ch >= 0x20000 && ch <= 0x2A6DF) || (ch >= 0x2A700 && ch <= 0x2B73F) ||
               (ch >= 0x2B740 && ch <= 0x2B81F) || (ch >= 0x2B820 && ch <= 0x2CEAF) ||
               (ch >= 0xF900 && ch <= 0xFAFF) || (ch >= 0x2F800 && ch <= 0x2FA1F);
    }

    void append(Encoded& result, const std::string& token) const {
        const auto found = vocab_.find(token);
        if (found == vocab_.end()) throw std::runtime_error("Token not in vocabulary: " + token);
        result.ids.push_back(found->second);
        result.tokens.push_back(token);
    }

    void split_word(const icu::UnicodeString& word, Encoded& result) const {
        std::vector<int32_t> boundaries{0};
        for (int32_t i = 0; i < word.length();) {
            i += U16_LENGTH(word.char32At(i));
            boundaries.push_back(i);
        }
        if (boundaries.size() - 1 > 100) {
            append(result, "[UNK]");
            return;
        }
        std::vector<std::string> pieces;
        for (std::size_t start = 0; start + 1 < boundaries.size();) {
            std::size_t end = boundaries.size() - 1;
            std::string best;
            while (end > start) {
                std::string candidate = start ? "##" : "";
                word.tempSubStringBetween(boundaries[start], boundaries[end]).toUTF8String(candidate);
                if (vocab_.count(candidate)) {
                    best = std::move(candidate);
                    break;
                }
                --end;
            }
            if (best.empty()) {
                append(result, "[UNK]");
                return;
            }
            pieces.push_back(best);
            start = end;
        }
        for (const auto& piece : pieces) append(result, piece);
    }
};
