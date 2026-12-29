// Use exactly the packing code used by the WASM worker. Never ship fixtures.
#[allow(dead_code)]
#[path = "../src/model.rs"]
mod model;

include!("../src/editor_grade_cases.rs");

fn main() {
    let mut records = Vec::new();
    for &(name, ref settings, inputs, expected) in CASES {
        let packed = model::PreparedGrade::new(settings).expect(name).gpu_parameters();
        records.push(format!("[{name:?},{packed:?},{inputs:?},{expected:?}]"));
    }
    println!("[{}]", records.join(","));
}
