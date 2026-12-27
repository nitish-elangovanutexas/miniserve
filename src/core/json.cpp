#include "miniserve/core/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <system_error>

#include "miniserve/core/error.hpp"
#include "miniserve/core/utf8.hpp"

namespace miniserve::json {
namespace {

[[noreturn]] void type_error(const char* wanted) {
    throw Error(ErrorCode::invalid_format, std::string("json: expected ") + wanted);
}

class Parser {
public:
    Parser(std::string_view text, const ParseOptions& options) : text_(text), options_(options) {}

    Value parse_document() {
        skip_whitespace();
        Value v = parse_value(0);
        skip_whitespace();
        if (pos_ != text_.size()) {
            fail("trailing characters");
        }
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        throw Error(ErrorCode::invalid_format,
                    "json: " + what + " at byte " + std::to_string(pos_));
    }

    bool at_end() const { return pos_ >= text_.size(); }

    char peek() const {
        if (at_end()) {
            fail("unexpected end of input");
        }
        return text_[pos_];
    }

    void expect(char c) {
        if (peek() != c) {
            fail(std::string("expected '") + c + "'");
        }
        ++pos_;
    }

    void skip_whitespace() {
        while (!at_end()) {
            const char c = text_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                return;
            }
            ++pos_;
        }
    }

    Value parse_value(std::size_t depth) {
        if (++values_ > options_.max_values) {
            fail("too many values");
        }
        switch (peek()) {
            case '{':
                return Value(parse_object(depth + 1));
            case '[':
                return Value(parse_array(depth + 1));
            case '"':
                return Value(parse_string());
            case 't':
                parse_literal("true");
                return Value(true);
            case 'f':
                parse_literal("false");
                return Value(false);
            case 'n':
                parse_literal("null");
                return Value(nullptr);
            default:
                return parse_number();
        }
    }

    void parse_literal(std::string_view word) {
        if (text_.substr(pos_, word.size()) != word) {
            fail("invalid literal");
        }
        pos_ += word.size();
    }

    Object parse_object(std::size_t depth) {
        if (depth > options_.max_depth) {
            fail("nesting too deep");
        }
        expect('{');
        Object members;
        skip_whitespace();
        if (peek() == '}') {
            ++pos_;
            return members;
        }
        for (;;) {
            skip_whitespace();
            std::string key = parse_string();
            skip_whitespace();
            expect(':');
            skip_whitespace();
            Value value = parse_value(depth);
            members.push_back(Member{std::move(key), std::move(value)});
            skip_whitespace();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect('}');
            break;
        }
        std::sort(members.begin(), members.end(),
                  [](const Member& a, const Member& b) { return a.key < b.key; });
        const auto dup =
            std::adjacent_find(members.begin(), members.end(),
                               [](const Member& a, const Member& b) { return a.key == b.key; });
        if (dup != members.end()) {
            fail("duplicate key \"" + dup->key + "\"");
        }
        return members;
    }

    Array parse_array(std::size_t depth) {
        if (depth > options_.max_depth) {
            fail("nesting too deep");
        }
        expect('[');
        Array items;
        skip_whitespace();
        if (peek() == ']') {
            ++pos_;
            return items;
        }
        for (;;) {
            skip_whitespace();
            items.push_back(parse_value(depth));
            skip_whitespace();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect(']');
            return items;
        }
    }

    unsigned parse_hex4() {
        if (text_.size() - pos_ < 4) {
            fail("short \\u escape");
        }
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            unsigned digit = 0;
            if (c >= '0' && c <= '9') {
                digit = static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                digit = static_cast<unsigned>(c - 'a') + 10U;
            } else if (c >= 'A' && c <= 'F') {
                digit = static_cast<unsigned>(c - 'A') + 10U;
            } else {
                fail("bad hex digit");
            }
            value = value * 16U + digit;
        }
        return value;
    }

    void parse_escape(std::string& out) {
        const char c = peek();
        ++pos_;
        switch (c) {
            case '"':
            case '\\':
            case '/':
                out.push_back(c);
                return;
            case 'b':
                out.push_back('\b');
                return;
            case 'f':
                out.push_back('\f');
                return;
            case 'n':
                out.push_back('\n');
                return;
            case 'r':
                out.push_back('\r');
                return;
            case 't':
                out.push_back('\t');
                return;
            case 'u':
                break;
            default:
                fail("unknown escape");
        }
        char32_t cp = parse_hex4();
        if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("unpaired surrogate");
        }
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (text_.substr(pos_, 2) != "\\u") {
                fail("unpaired surrogate");
            }
            pos_ += 2;
            const char32_t low = parse_hex4();
            if (low < 0xDC00 || low > 0xDFFF) {
                fail("unpaired surrogate");
            }
            cp = 0x10000 + ((cp - 0xD800) << 10U) + (low - 0xDC00);
        }
        utf8::append(out, cp);
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        for (;;) {
            // Copy the longest run of plain ASCII in one step.
            const std::size_t start = pos_;
            while (pos_ < text_.size()) {
                const auto b = static_cast<unsigned char>(text_[pos_]);
                if (b < 0x20 || b >= 0x80 || b == '"' || b == '\\') {
                    break;
                }
                ++pos_;
            }
            out.append(text_.substr(start, pos_ - start));
            const auto b = static_cast<unsigned char>(peek());
            if (b == '"') {
                ++pos_;
                return out;
            }
            if (b == '\\') {
                ++pos_;
                parse_escape(out);
            } else if (b < 0x20) {
                fail("unescaped control character");
            } else {
                const utf8::Decoded d = utf8::decode(text_, pos_);
                if (d.length == 0) {
                    fail("invalid UTF-8");
                }
                out.append(text_.substr(pos_, d.length));
                pos_ += d.length;
            }
        }
    }

    bool digit_at(std::size_t i) const {
        return i < text_.size() && text_[i] >= '0' && text_[i] <= '9';
    }

    void skip_digits() {
        if (!digit_at(pos_)) {
            fail("invalid number");
        }
        while (digit_at(pos_)) {
            ++pos_;
        }
    }

    Value parse_number() {
        const std::size_t start = pos_;
        if (peek() == '-') {
            ++pos_;
        }
        if (digit_at(pos_) && text_[pos_] == '0') {
            ++pos_;
            if (digit_at(pos_)) {
                fail("leading zero");
            }
        } else {
            skip_digits();
        }
        bool integral = true;
        if (pos_ < text_.size() && text_[pos_] == '.') {
            integral = false;
            ++pos_;
            skip_digits();
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            integral = false;
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) {
                ++pos_;
            }
            skip_digits();
        }
        const char* first = text_.data() + start;
        const char* last = text_.data() + pos_;
        if (integral) {
            std::int64_t i = 0;
            const auto r = std::from_chars(first, last, i);
            if (r.ec == std::errc() && r.ptr == last) {
                return Value(i);
            }
        }
        double d = 0;
        const auto r = std::from_chars(first, last, d);
        if (r.ec != std::errc() || r.ptr != last) {
            fail("number out of range");
        }
        return Value(d);
    }

    std::string_view text_;
    ParseOptions options_;
    std::size_t pos_ = 0;
    std::size_t values_ = 0;
};

}  // namespace

bool Value::as_bool() const {
    if (const bool* b = std::get_if<bool>(&data_)) {
        return *b;
    }
    type_error("a boolean");
}

std::int64_t Value::as_int() const {
    if (const std::int64_t* i = std::get_if<std::int64_t>(&data_)) {
        return *i;
    }
    type_error("an integer");
}

double Value::as_number() const {
    if (const double* d = std::get_if<double>(&data_)) {
        return *d;
    }
    if (const std::int64_t* i = std::get_if<std::int64_t>(&data_)) {
        return static_cast<double>(*i);
    }
    type_error("a number");
}

const std::string& Value::as_string() const {
    if (const std::string* s = std::get_if<std::string>(&data_)) {
        return *s;
    }
    type_error("a string");
}

const Array& Value::as_array() const {
    if (const Array* a = std::get_if<Array>(&data_)) {
        return *a;
    }
    type_error("an array");
}

const Object& Value::as_object() const {
    if (const Object* o = std::get_if<Object>(&data_)) {
        return *o;
    }
    type_error("an object");
}

const Value* Value::find(std::string_view key) const {
    const Object& members = as_object();
    const auto it = std::lower_bound(members.begin(), members.end(), key,
                                     [](const Member& m, std::string_view k) { return m.key < k; });
    if (it == members.end() || it->key != key) {
        return nullptr;
    }
    return &it->value;
}

const Value& Value::at(std::string_view key) const {
    if (const Value* v = find(key)) {
        return *v;
    }
    throw Error(ErrorCode::invalid_format, "json: missing key \"" + std::string(key) + "\"");
}

Value parse(std::string_view text, const ParseOptions& options) {
    return Parser(text, options).parse_document();
}

void append_quoted(std::string& out, std::string_view text) {
    static constexpr std::array<char, 16> kHex = {'0', '1', '2', '3', '4', '5', '6', '7',
                                                  '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
    out.push_back('"');
    for (const char c : text) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default: {
                const auto b = static_cast<unsigned char>(c);
                if (b < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[b >> 4U]);
                    out.push_back(kHex[b & 0xFU]);
                } else {
                    out.push_back(c);
                }
            }
        }
    }
    out.push_back('"');
}

}  // namespace miniserve::json
