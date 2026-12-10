#pragma once

#include <algorithm>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

bool identifier(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-';
}

// Coalesce rules whose productions are identical after replacing each rule
// reference with its equivalence class. Starting with the coarsest partition
// also lets distinct but equivalent recursive JSON rules share one production.
// This operates only on the pinned XGrammar printer's output for Ollama-built
// tool structural tags. An unfamiliar rule form declines conversion.
std::string compact_tool_rules(const std::string& source) {
    struct Rule {
        std::string_view name, body;
        std::vector<std::pair<std::string_view, int>> parts;
    };
    std::string_view text = source;
    std::vector<Rule> rules;
    std::unordered_map<std::string_view, int> index;
    for (size_t line = 0; line < text.size();) {
        size_t end = text.find('\n', line);
        if (end == std::string_view::npos) end = text.size();
        size_t i = line;
        while (i < end && identifier(text[i])) ++i;
        if (i > line && text.substr(i, 5) == " ::= ") {
            if (!rules.empty()) {
                auto begin = rules.back().body.data() - text.data();
                rules.back().body = text.substr(begin, line - begin);
            }
            auto name = text.substr(line, i-line);
            // These words have a second meaning outside quoted expressions.
            if (name == "TagDispatch" || name == "TokenTagDispatch" || name == "Token" ||
                name == "ExcludeToken" || name == "Regex" || name == "Substring" ||
                name == "loop_after_dispatch" || name == "excludes" || name == "json_string" ||
                name == "true" || name == "false") {
                return {};
            }
            if (!index.emplace(name, rules.size()).second) return {};
            rules.push_back({name, text.substr(i + 5), {}});
        } else if (i > line && text.substr(i, 1) == "[") {
            return {};
        }
        line = end + 1;
    }
    if (rules.size() < 2 || index.find("root") == index.end() || source.find('\0') != std::string::npos) return {};
    for (auto& rule : rules) {
        size_t i = 0, literal = 0;
        while (i < rule.body.size()) {
            char c = rule.body[i];
            if (c == '"' || c == '[') {
                const char end = c == '[' ? ']' : c;
                for (++i; i < rule.body.size() && rule.body[i] != end; ++i) {
                    if (rule.body[i] == '\\') ++i;
                }
                if (i >= rule.body.size()) return {};
                ++i;
            } else if (identifier(c)) {
                size_t first = i++;
                while (i < rule.body.size() && identifier(rule.body[i])) ++i;
                auto it = index.find(rule.body.substr(first, i - first));
                if (it != index.end()) {
                    rule.parts.push_back({rule.body.substr(literal, first - literal), it->second});
                    literal = i;
                }
            } else {
                ++i;
            }
        }
        rule.parts.push_back({rule.body.substr(literal), -1});
    }
    std::vector<int> classes(rules.size()), refined(rules.size());
    classes[index.at("root")] = 1;
    for (int pass = 0; pass < 64; ++pass) {
        std::unordered_map<std::string, int> signatures;
        signatures.reserve(rules.size());
        for (size_t i = 0; i < rules.size(); ++i) {
            std::string key = std::to_string(classes[i]);
            for (const auto& [part, ref] : rules[i].parts) {
                // Embedded NUL is unavailable in the pinned grammar printer
                // output, so fields cannot collide when concatenated.
                key.push_back('\0');
                key.append(part);
                if (ref >= 0) {
                    key.push_back('\0');
                    key.append(std::to_string(classes[ref]));
                }
            }
            refined[i] = signatures.emplace(std::move(key), signatures.size()).first->second;
        }
        if (classes == refined) {
            std::string result;
            std::vector<size_t> representatives(signatures.size(), rules.size());
            for (size_t i = 0; i < rules.size(); ++i) {
                representatives[classes[i]] = std::min(i, representatives[classes[i]]);
            }
            std::vector<std::string> names;
            for (size_t group = 0; group < representatives.size(); ++group) {
                names.push_back(rules[representatives[group]].name == "root" ? "root" : "r" + std::to_string(group));
            }
            for (size_t group = 0; group < representatives.size(); ++group) {
                result.append(names[group]);
                result.append(" ::= ");
                for (const auto& [part, ref] : rules[representatives[group]].parts) {
                    result.append(part);
                    if (ref >= 0) result.append(names[classes[ref]]);
                }
            }
            return result;
        }
        classes.swap(refined);
    }
    return {};
}
}  // namespace
