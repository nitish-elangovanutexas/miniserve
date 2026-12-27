#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace miniserve::json {

class Value;
struct Member;

using Array = std::vector<Value>;
/// Members are kept sorted by key and keys are unique, so lookup is a binary search.
using Object = std::vector<Member>;

class Value {
public:
    // Defined below Member: until that type is complete, the variant cannot be
    // constructed or destroyed.
    Value();
    explicit Value(std::nullptr_t);
    explicit Value(bool b);
    explicit Value(std::int64_t i);
    explicit Value(double d);
    explicit Value(std::string s);
    explicit Value(Array a);
    explicit Value(Object o);
    Value(const Value&);
    Value(Value&&) noexcept;
    Value& operator=(const Value&);
    Value& operator=(Value&&) noexcept;
    ~Value();

    bool is_null() const noexcept;
    bool is_bool() const noexcept;
    bool is_int() const noexcept;
    bool is_number() const noexcept;
    bool is_string() const noexcept;
    bool is_array() const noexcept;
    bool is_object() const noexcept;

    // Each accessor throws Error(invalid_format) if the value has another type.
    bool as_bool() const;
    std::int64_t as_int() const;
    double as_number() const;  // accepts integers
    const std::string& as_string() const;
    const Array& as_array() const;
    const Object& as_object() const;

    /// Member of an object, or nullptr if absent. Throws if this is not an object.
    const Value* find(std::string_view key) const;
    /// Member of an object. Throws Error(invalid_format) if absent.
    const Value& at(std::string_view key) const;

private:
    std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Array, Object> data_;
};

struct Member {
    std::string key;
    Value value;
};

inline Value::Value() : data_(nullptr) {}
inline Value::Value(std::nullptr_t) : data_(nullptr) {}
inline Value::Value(bool b) : data_(b) {}
inline Value::Value(std::int64_t i) : data_(i) {}
inline Value::Value(double d) : data_(d) {}
inline Value::Value(std::string s) : data_(std::move(s)) {}
inline Value::Value(Array a) : data_(std::move(a)) {}
inline Value::Value(Object o) : data_(std::move(o)) {}
// NOLINTBEGIN(readability-redundant-inline-specifier): these are defaulted after
// their first declaration, so only the specifier guarantees they are inline.
inline Value::Value(const Value&) = default;
inline Value::Value(Value&&) noexcept = default;
inline Value& Value::operator=(const Value&) = default;
inline Value& Value::operator=(Value&&) noexcept = default;
inline Value::~Value() = default;
// NOLINTEND(readability-redundant-inline-specifier)

inline bool Value::is_null() const noexcept {
    return std::holds_alternative<std::nullptr_t>(data_);
}
inline bool Value::is_bool() const noexcept {
    return std::holds_alternative<bool>(data_);
}
inline bool Value::is_int() const noexcept {
    return std::holds_alternative<std::int64_t>(data_);
}
inline bool Value::is_number() const noexcept {
    return is_int() || std::holds_alternative<double>(data_);
}
inline bool Value::is_string() const noexcept {
    return std::holds_alternative<std::string>(data_);
}
inline bool Value::is_array() const noexcept {
    return std::holds_alternative<Array>(data_);
}
inline bool Value::is_object() const noexcept {
    return std::holds_alternative<Object>(data_);
}

struct ParseOptions {
    std::size_t max_depth = 64;
    /// Upper bound on the number of values, to bound memory on hostile input.
    std::size_t max_values = 4'000'000;
};

/// Strict RFC 8259 parser: one value, valid UTF-8, no duplicate keys, no
/// comments, no trailing commas. Throws Error(invalid_format).
Value parse(std::string_view text, const ParseOptions& options = {});

/// Appends `text` as a quoted JSON string. `text` must be valid UTF-8.
void append_quoted(std::string& out, std::string_view text);

}  // namespace miniserve::json
