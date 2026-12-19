// raw_vec.h -- a byte-backed array that does not zero its elements.
//
// The VAE decode allocates several GiB of host scratch (tile frames, the output
// image, the stitched bands) and every byte is written before it is read.  A
// std::vector's resize() value-initialises all of it at ~1.6 GB/s, which was
// the hidden ~3 s in the M5 video-decode timer.  Use this where an uninitialised
// allocation is safe.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>

template <class T>
class UninitVec {
public:
    UninitVec() = default;
    ~UninitVec() { std::free(p_); }

    UninitVec(const UninitVec &) = delete;
    UninitVec &operator=(const UninitVec &) = delete;

    UninitVec(UninitVec &&o) noexcept : p_(o.p_), n_(o.n_) {
        o.p_ = nullptr;
        o.n_ = 0;
    }
    UninitVec &operator=(UninitVec &&o) noexcept {
        if (this != &o) {
            std::free(p_);
            p_ = o.p_;
            n_ = o.n_;
            o.p_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    // Free any old storage and allocate n elements without touching them.
    void reset(size_t n) {
        std::free(p_);
        p_ = n ? static_cast<T *>(std::malloc(n * sizeof(T))) : nullptr;
        if (n && !p_) throw std::bad_alloc();
        n_ = n;
    }
    void clear() {
        std::free(p_);
        p_ = nullptr;
        n_ = 0;
    }

    T *data() { return p_; }
    const T *data() const { return p_; }
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    T &operator[](size_t i) { return p_[i]; }
    const T &operator[](size_t i) const { return p_[i]; }

private:
    T *p_ = nullptr;
    size_t n_ = 0;
};
