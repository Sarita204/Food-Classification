function result = label_counting(imageset)
 
try
    if isempty(imageset.Labels)
        result = table;
        return;
    end
    [u, c] = groupAndCountLabels(imageset);
    result = table(u, c, 'VariableNames', {'Label', 'Count'});
catch e
    throw(e)
end
end
