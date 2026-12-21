#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <ostream>
#include <span>
#include <vector>

#include "eml/core/memory.hpp"
#include "eml/core/types.hpp"

namespace eml {

/// Dense row-major matrix with 64-byte aligned storage.
///
/// The element type is a template parameter so integer label matrices, float
/// and double data can share one implementation. Most of the library works on
/// `Mat` (Matrix<Real>).
template <class T>
class Matrix {
 public:
  using value_type = T;
  using storage_type = std::vector<T, AlignedAllocator<T, 64>>;

  Matrix() = default;

  Matrix(Index rows, Index cols) : rows_(rows), cols_(cols) {
    if (rows < 0 || cols < 0) throw ShapeError("Matrix: negative dimensions");
    data_.resize(static_cast<Size>(rows) * static_cast<Size>(cols));
  }

  Matrix(Index rows, Index cols, const T& value) : Matrix(rows, cols) {
    std::fill(data_.begin(), data_.end(), value);
  }

  Matrix(std::initializer_list<std::initializer_list<T>> init) {
    rows_ = static_cast<Index>(init.size());
    cols_ = rows_ > 0 ? static_cast<Index>(init.begin()->size()) : 0;
    data_.reserve(static_cast<Size>(rows_ * cols_));
    for (const auto& row : init) {
      if (static_cast<Index>(row.size()) != cols_)
        throw ShapeError("Matrix: ragged initializer list");
      data_.insert(data_.end(), row.begin(), row.end());
    }
  }

  static Matrix zeros(Index rows, Index cols) { return Matrix(rows, cols, T(0)); }
  static Matrix ones(Index rows, Index cols) { return Matrix(rows, cols, T(1)); }

  static Matrix eye(Index n) {
    Matrix m(n, n, T(0));
    for (Index i = 0; i < n; ++i) m(i, i) = T(1);
    return m;
  }

  static Matrix from_rows(const std::vector<std::vector<T>>& rows) {
    if (rows.empty()) return {};
    const Index c = static_cast<Index>(rows.front().size());
    Matrix m(static_cast<Index>(rows.size()), c);
    for (Index i = 0; i < m.rows(); ++i) {
      if (static_cast<Index>(rows[static_cast<Size>(i)].size()) != c)
        throw ShapeError("Matrix::from_rows: ragged rows");
      std::copy(rows[static_cast<Size>(i)].begin(), rows[static_cast<Size>(i)].end(), m.row(i).begin());
    }
    return m;
  }

  Index rows() const { return rows_; }
  Index cols() const { return cols_; }
  Index size() const { return rows_ * cols_; }
  bool empty() const { return size() == 0; }

  T* data() { return data_.data(); }
  const T* data() const { return data_.data(); }
  const storage_type& storage() const { return data_; }
  storage_type& storage() { return data_; }

  T& operator()(Index i, Index j) { return data_[static_cast<Size>(i * cols_ + j)]; }
  const T& operator()(Index i, Index j) const { return data_[static_cast<Size>(i * cols_ + j)]; }
  T& operator[](Index k) { return data_[static_cast<Size>(k)]; }
  const T& operator[](Index k) const { return data_[static_cast<Size>(k)]; }

  T& at(Index i, Index j) {
    check_bounds(i, j);
    return (*this)(i, j);
  }
  const T& at(Index i, Index j) const {
    check_bounds(i, j);
    return (*this)(i, j);
  }

  /// Contiguous view of a row.
  std::span<T> row(Index i) {
    return {data_.data() + static_cast<Size>(i * cols_), static_cast<Size>(cols_)};
  }
  std::span<const T> row(Index i) const {
    return {data_.data() + static_cast<Size>(i * cols_), static_cast<Size>(cols_)};
  }

  std::vector<T> col(Index j) const {
    std::vector<T> out(static_cast<Size>(rows_));
    for (Index i = 0; i < rows_; ++i) out[static_cast<Size>(i)] = (*this)(i, j);
    return out;
  }

  void fill(const T& value) { std::fill(data_.begin(), data_.end(), value); }

  Matrix transpose() const {
    Matrix out(cols_, rows_);
    for (Index i = 0; i < rows_; ++i)
      for (Index j = 0; j < cols_; ++j) out(j, i) = (*this)(i, j);
    return out;
  }

  /// Copy of a sub-block.
  Matrix block(Index r0, Index c0, Index nrows, Index ncols) const {
    if (r0 < 0 || c0 < 0 || nrows < 0 || ncols < 0 || r0 + nrows > rows_ || c0 + ncols > cols_)
      throw ShapeError("Matrix::block: out of bounds");
    Matrix out(nrows, ncols);
    for (Index i = 0; i < nrows; ++i)
      std::copy_n(row(r0 + i).begin() + c0, static_cast<Size>(ncols), out.row(i).begin());
    return out;
  }

  Matrix reshape(Index new_rows, Index new_cols) const {
    if (new_rows * new_cols != size()) throw ShapeError("Matrix::reshape: incompatible shape");
    Matrix out = *this;
    out.rows_ = new_rows;
    out.cols_ = new_cols;
    return out;
  }

  bool operator==(const Matrix& other) const {
    return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;
  }

 private:
  void check_bounds(Index i, Index j) const {
    if (i < 0 || i >= rows_ || j < 0 || j >= cols_) throw ShapeError("Matrix: index out of bounds");
  }

  Index rows_ = 0;
  Index cols_ = 0;
  storage_type data_;
};

using Mat = Matrix<Real>;

/// 1D floating point vector.
using Vec = std::vector<Real>;

/// Integer class labels.
using Labels = std::vector<Label>;

template <class T>
std::ostream& operator<<(std::ostream& os, const Matrix<T>& m) {
  os << "Matrix(" << m.rows() << "x" << m.cols() << ")\n";
  for (Index i = 0; i < m.rows(); ++i) {
    os << "  [";
    for (Index j = 0; j < m.cols(); ++j) {
      if (j) os << ", ";
      os << m(i, j);
    }
    os << "]\n";
  }
  return os;
}

}  // namespace eml
