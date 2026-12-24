// stbl/mac/ane: a C interface to Core AI (Apple's on-device model runtime, macOS 27) for the engine's Objective-C++.
// Core AI's API is Swift only, so this file is built into its own dylib (libstbl_ane.dylib) that libstbl.dylib loads
// with dlopen when the ANE path is asked for (STBL_MAC_ANE=1). See ane.h for the C side and docs/mac/ane.md.
//
// Every call is synchronous: the calling thread blocks until Core AI is done. Inputs and outputs are views of the
// caller's Metal buffers (shared storage), so nothing is copied.
import CoreAI
import Foundation
import Metal

final class AneFn {
    let model: AIModel
    let fn: InferenceFunction
    let inNames: [String]
    let outNames: [String]
    init(model: AIModel, fn: InferenceFunction) {
        self.model = model
        self.fn = fn
        inNames = fn.descriptor.inputNames
        outNames = fn.descriptor.outputNames
    }
}

// a value (ane.h StblAneValue): 8 int64 = id<MTLBuffer> (unretained), byte offset, dtype (0 f16, 1 f32, 2 bf16, 3 i32),
// rank, shape[4] (row-major contiguous)
struct StblAneValue {
    var buf: UnsafeMutableRawPointer?
    var off: Int
    var dtype: Int32
    var rank: Int32
    var shape: (Int, Int, Int, Int)
    init(_ p: UnsafeRawPointer, _ i: Int) {
        let q = p.assumingMemoryBound(to: Int64.self) + 8 * i
        buf = UnsafeMutableRawPointer(bitPattern: Int(q[0]))
        off = Int(q[1]); dtype = Int32(q[2]); rank = Int32(q[3])
        shape = (Int(q[4]), Int(q[5]), Int(q[6]), Int(q[7]))
    }
}

private func scalar(_ d: Int32) -> NDArray.ScalarType {
    switch d {
    case 1: return .float32
    case 2: return .bfloat16
    case 3: return .int32
    default: return .float16
    }
}

private func shapeOf(_ v: StblAneValue) -> [Int] {
    let s = [v.shape.0, v.shape.1, v.shape.2, v.shape.3]
    return Array(s[0..<Int(v.rank)])
}

private func setErr(_ err: UnsafeMutablePointer<CChar>?, _ n: Int32, _ msg: String) {
    guard let err = err, n > 0 else { return }
    let b = Array(msg.utf8.prefix(Int(n) - 1))
    for (i, c) in b.enumerated() { err[i] = CChar(bitPattern: c) }
    err[b.count] = 0
}

// Runs an async body on a fresh task and blocks the calling (non-Swift-concurrency) thread until it ends.
final class Box<T>: @unchecked Sendable { var r: Result<T, Error>? = nil; init() {} }
private func blocking<T>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let box = Box<T>()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do { box.r = .success(try await body()) } catch { box.r = .failure(error) }
        sem.signal()
    }
    sem.wait()
    return try box.r!.get()
}

// unit: 0 default, 1 neural engine, 2 gpu, 3 cpu. Returns a handle (or nil with err).
@_cdecl("stbl_ane_load")
public func stbl_ane_load(_ path: UnsafePointer<CChar>, _ fnName: UnsafePointer<CChar>?, _ unit: Int32,
                          _ err: UnsafeMutablePointer<CChar>?, _ errLen: Int32) -> UnsafeMutableRawPointer? {
    let url = URL(fileURLWithPath: String(cString: path))
    let name = fnName.map { String(cString: $0) }
    do {
        let f: AneFn = try blocking {
            let opts: SpecializationOptions
            switch unit {
            case 1: opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            case 2: opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
            case 3: opts = .cpuOnly
            default: opts = .default
            }
            let m = try await AIModel(contentsOf: url, options: opts)
            let fname = name ?? m.functionNames[0]
            guard let fn = try m.loadFunction(named: fname) else {
                throw NSError(domain: "stbl_ane", code: 1, userInfo: [NSLocalizedDescriptionKey: "no function \(fname)"])
            }
            return AneFn(model: m, fn: fn)
        }
        return Unmanaged.passRetained(f).toOpaque()
    } catch {
        setErr(err, errLen, "\(error)")
        return nil
    }
}

@_cdecl("stbl_ane_free")
public func stbl_ane_free(_ h: UnsafeMutableRawPointer?) {
    guard let h = h else { return }
    Unmanaged<AneFn>.fromOpaque(h).release()
}

// names of input i / output i (pointer valid while the handle lives); nil past the end
@_cdecl("stbl_ane_io_name")
public func stbl_ane_io_name(_ h: UnsafeMutableRawPointer, _ output: Int32, _ i: Int32, _ out: UnsafeMutablePointer<CChar>, _ n: Int32) -> Int32 {
    let f = Unmanaged<AneFn>.fromOpaque(h).takeUnretainedValue()
    let names = output != 0 ? f.outNames : f.inNames
    if i < 0 || Int(i) >= names.count { return 0 }
    setErr(out, n, names[Int(i)])
    return 1
}

// Runs the function: inputs and outputs in the order of the function's descriptor names. Returns 0 on success.
@_cdecl("stbl_ane_run")
public func stbl_ane_run(_ h: UnsafeMutableRawPointer, _ ins: UnsafeRawPointer, _ nIn: Int32,
                         _ outs: UnsafeRawPointer, _ nOut: Int32,
                         _ err: UnsafeMutablePointer<CChar>?, _ errLen: Int32) -> Int32 {
    let f = Unmanaged<AneFn>.fromOpaque(h).takeUnretainedValue()
    if Int(nIn) != f.inNames.count || Int(nOut) != f.outNames.count {
        setErr(err, errLen, "stbl_ane_run: \(nIn) inputs / \(nOut) outputs given, the function has \(f.inNames.count) / \(f.outNames.count)")
        return 1
    }
    var inVals0: [String: InferenceFunction.AsyncValue] = [:]
    for i in 0..<Int(nIn) {
        let v = StblAneValue(ins, i)
        let b = Unmanaged<AnyObject>.fromOpaque(v.buf!).takeUnretainedValue() as! MTLBuffer
        inVals0[f.inNames[i]] = unsafe InferenceFunction.AsyncValue(unsafeBuffer: b, byteOffset: v.off, scalarType: scalar(v.dtype), shape: shapeOf(v))
    }
    let inVals = inVals0
    let outArr = (0..<Int(nOut)).map { StblAneValue(outs, $0) }
    let names = f.outNames
    do {
        try blocking {
            let stream = ComputeStream()
            try encodeWithOutputs(f.fn, inVals, outArr, names, stream)
            await stream.currentWorkCompleted()
        }
        return 0
    } catch {
        setErr(err, errLen, "\(error)")
        return 2
    }
}

private func mv(_ v: StblAneValue) -> InferenceFunction.AsyncMutableValue {
    let b = Unmanaged<AnyObject>.fromOpaque(v.buf!).takeUnretainedValue() as! MTLBuffer
    return unsafe InferenceFunction.AsyncMutableValue(unsafeBuffer: b, byteOffset: v.off, scalarType: scalar(v.dtype), shape: shapeOf(v))
}

private func encodeWithOutputs(_ fn: InferenceFunction, _ ins: [String: InferenceFunction.AsyncValue], _ outs: [StblAneValue],
                               _ names: [String], _ stream: ComputeStream) throws {
    switch outs.count {
    case 1:
        var a = mv(outs[0])
        var v = InferenceFunction.AsyncMutableViews()
        v.insert(&a, for: names[0])
        _ = try fn.encode(inputs: ins, outputViews: v, to: stream)
    case 2:
        var a = mv(outs[0]), b = mv(outs[1])
        var v = InferenceFunction.AsyncMutableViews()
        v.insert(&a, for: names[0]); v.insert(&b, for: names[1])
        _ = try fn.encode(inputs: ins, outputViews: v, to: stream)
    case 3:
        var a = mv(outs[0]), b = mv(outs[1]), c = mv(outs[2])
        var v = InferenceFunction.AsyncMutableViews()
        v.insert(&a, for: names[0]); v.insert(&b, for: names[1]); v.insert(&c, for: names[2])
        _ = try fn.encode(inputs: ins, outputViews: v, to: stream)
    case 4:
        var a = mv(outs[0]), b = mv(outs[1]), c = mv(outs[2]), d = mv(outs[3])
        var v = InferenceFunction.AsyncMutableViews()
        v.insert(&a, for: names[0]); v.insert(&b, for: names[1]); v.insert(&c, for: names[2]); v.insert(&d, for: names[3])
        _ = try fn.encode(inputs: ins, outputViews: v, to: stream)
    default:
        throw NSError(domain: "stbl_ane", code: 3, userInfo: [NSLocalizedDescriptionKey: "1 to 4 outputs supported"])
    }
}
