abstract type AbstractContactAssembler end

"""
    assemble_contact_matrix(assembler, args...; kwargs...)

Backend-agnostic entrypoint for contact assembly.
Concrete assemblers should provide their own method with
problem-specific arguments.
"""
function assemble_contact_matrix(::AbstractContactAssembler, args...; kwargs...)
  throw(MethodError(assemble_contact_matrix, (args...,)))
end
